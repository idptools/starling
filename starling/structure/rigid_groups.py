"""
Putting folded regions with known coordinates into reconstructed 3D conformations (EXPERIMENTAL).

Generating disordered regions around folded domains is experimental. This
module puts the domain itself into the structures, to a few tenths of an
Angstrom from the known coordinates; how the disordered regions interact
with it has not been validated. See the warning on
starling.inference.constraints.StructureConstraint. The functions here may
change.

A rigid group is a set of residues whose C-alpha coordinates are known, from
a PDB structure say, and which are held rigid relative to one another: a
folded domain. The residues outside every rigid group are disordered and
come from STARLING.

STARLING's distance maps hold a folded domain only approximately (guidance
with StructureConstraint gets the domain's block of a map to within 2-3 A,
RMSD, of the PDB's distances), so the domain itself is put in here, in 3D:

1. impose_on_maps() writes each group's exact distances into the distance
   maps before they are turned into coordinates, so the reconstruction
   places the disordered residues around a domain of the right shape.
2. build_rigid_groups() mirrors any conformation that came out with its
   groups left-handed (distances do not say which way round a structure is)
   and superimposes the known coordinates on each group.
3. move_out_of_rigid_groups() moves disordered residues that were placed
   inside a group out of it, so that relaxation
   (starling.minimizer.relax_conformations with rigid_groups) starts with
   the chain on the outside of every folded domain.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from starling.structure.helix import _superimpose

# Fewest residues a rigid group can have. With fewer than four points a
# structure and its mirror image cannot be told apart.
MIN_RIGID_GROUP_RESIDUES: Final[int] = 4

# A disordered residue closer than this (Angstroms) to a residue of a rigid
# group is moved out of the group before relaxation. Mpipi-GG's Wang-Frenkel
# sigma is 5.5-6.6 A for most residue pairs, so beads this close are well up
# the repulsive wall; left there, relaxation pushes them out on whichever
# side is nearest, which for a residue next to the junction can be the far
# side of a strand from the residue it is bonded to, where it stays stuck.
DEFAULT_CLEARANCE: Final[float] = 5.5

# Residues this close in sequence to a group residue are allowed inside the
# clearance of it: the bonded neighbour sits at 3.8 A and the next at 5-7 A
CLEARANCE_MIN_SEPARATION: Final[int] = 3

# Distance (Angstroms) an overlapping residue is moved per iteration, and the
# most iterations tried: enough to cross a domain 100 A across
MOVE_OUT_STEP: Final[float] = 0.5
MOVE_OUT_MAX_ITERATIONS: Final[int] = 200


@dataclass(frozen=True, eq=False)
class RigidGroup:
    """
    Residues with known C-alpha coordinates that move as one rigid body.

    Attributes
    ----------
    indices : np.ndarray
        Indices of the group's residues in the full sequence, 0-based,
        strictly increasing, shape (n_group,). They need not be contiguous:
        a domain with a disordered loop inserted in it is one group.
    coordinates : np.ndarray
        C-alpha coordinates of those residues in Angstroms, shape
        (n_group, 3), float64.
    """

    indices: np.ndarray
    coordinates: np.ndarray

    def __post_init__(self) -> None:
        """Check the indices and coordinates, and store them as arrays that cannot be written to."""
        raw_indices = np.asarray(self.indices)
        if raw_indices.ndim != 1 or raw_indices.dtype.kind not in "iu":
            raise ValueError("the indices of a rigid group must be a 1D array of integers")
        indices = raw_indices.astype(np.int64)
        coordinates = np.array(self.coordinates, dtype=np.float64)

        if len(indices) < MIN_RIGID_GROUP_RESIDUES:
            raise ValueError(f"a rigid group needs at least {MIN_RIGID_GROUP_RESIDUES} residues, got {len(indices)}")
        if indices[0] < 0 or (np.diff(indices) <= 0).any():
            raise ValueError("the indices of a rigid group must be non-negative and strictly increasing")
        if coordinates.shape != (len(indices), 3):
            raise ValueError(
                f"a rigid group of {len(indices)} residues needs coordinates of shape ({len(indices)}, 3), got "
                f"{coordinates.shape}"
            )
        if not np.isfinite(coordinates).all():
            raise ValueError("the coordinates of a rigid group contain non-finite values")

        indices.setflags(write=False)
        coordinates.setflags(write=False)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "coordinates", coordinates)

    def __len__(self) -> int:
        """Number of residues in the group."""
        return len(self.indices)

    def reference_distances(self) -> np.ndarray:
        """
        Distances between every pair of the group's residues.

        Returns
        -------
        np.ndarray
            Distances in Angstroms, shape (n_group, n_group), float64.
        """
        difference = self.coordinates[:, None, :] - self.coordinates[None, :, :]
        return np.asarray(np.linalg.norm(difference, axis=-1))


def validate_rigid_groups(groups: Iterable[RigidGroup], n_residues: int) -> list[RigidGroup]:
    """
    Check a set of rigid groups against a sequence.

    Parameters
    ----------
    groups : iterable of RigidGroup
        The groups to check.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    list of RigidGroup
        The groups, ordered by their first residue.

    Raises
    ------
    ValueError
        If a group is not a RigidGroup, reaches past the end of the
        sequence, or shares a residue with another group.
    """
    checked = list(groups)
    claimed = np.zeros(n_residues, dtype=bool)
    for group in checked:
        if not isinstance(group, RigidGroup):
            raise ValueError(f"rigid groups must be RigidGroup objects, got {type(group).__name__}")
        if group.indices[-1] >= n_residues:
            raise ValueError(
                f"a rigid group has residue index {int(group.indices[-1])}, which is past the end of a sequence of "
                f"{n_residues} residues (indices are 0-based)"
            )
        if claimed[group.indices].any():
            shared = group.indices[claimed[group.indices]]
            raise ValueError(f"residue(s) {shared.tolist()} are in more than one rigid group")
        claimed[group.indices] = True
    return sorted(checked, key=lambda group: int(group.indices[0]))


def disordered_region_labels(groups: Sequence[RigidGroup], n_residues: int) -> np.ndarray:
    """
    Label every residue with the disordered region it is in.

    A disordered region is a run of consecutive residues that are in no
    rigid group: a tail, a linker between two domains, or a loop inside one.

    Parameters
    ----------
    groups : sequence of RigidGroup
        The rigid groups.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    np.ndarray
        Integer array of shape (n_residues,): 0 for residues in a rigid
        group, and 1, 2, ... for the disordered regions from the N-terminus.
    """
    disordered = np.ones(n_residues, dtype=bool)
    for group in groups:
        disordered[group.indices] = False

    # a region starts at every disordered residue whose predecessor is not disordered
    starts = disordered & ~np.concatenate(([False], disordered[:-1]))
    return np.where(disordered, np.cumsum(starts), 0)


def impose_on_maps(distance_maps: np.ndarray, groups: Sequence[RigidGroup]) -> np.ndarray:
    """
    Write every rigid group's own distances into a set of distance maps.

    Parameters
    ----------
    distance_maps : np.ndarray
        Distance maps in Angstroms, shape (n_frames, n_residues, n_residues).
    groups : sequence of RigidGroup
        The rigid groups.

    Returns
    -------
    np.ndarray
        A copy of the maps in which the distances between residues of the
        same group are the group's reference distances. Everything else is
        as it was.
    """
    imposed = np.array(distance_maps, copy=True)
    for group in groups:
        rows, columns = np.ix_(group.indices, group.indices)
        imposed[:, rows, columns] = group.reference_distances()
    return imposed


def left_handed_frames(coordinates: np.ndarray, groups: Sequence[RigidGroup]) -> np.ndarray:
    """
    Find the conformations whose rigid groups came out as mirror images.

    The known coordinates of every group, and their mirror image, are
    superimposed on the group's residues. A conformation counts as mirrored
    if, summed over its groups, the mirror images fit better.

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    groups : sequence of RigidGroup
        The rigid groups.

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_frames,), True where the conformation is
        better matched by the mirror images of its groups.
    """
    proper_residual = np.zeros(len(coordinates))
    mirror_residual = np.zeros(len(coordinates))
    for group in groups:
        current = coordinates[:, group.indices]
        proper_residual += _superimpose(group.coordinates, current)[1]
        mirror_residual += _superimpose(group.coordinates, current, reflect=True)[1]
    return mirror_residual < proper_residual


def build_rigid_groups(coordinates: npt.ArrayLike, groups: Iterable[RigidGroup]) -> np.ndarray:
    """
    Put the known coordinates of every rigid group into a set of conformations.

    For each conformation:

    1. If its groups are better matched by their mirror images, the whole
       conformation is mirrored (which changes no distance).
    2. Each group's known coordinates are superimposed on the group's
       residues and replace them.

    Nothing else moves, so the conformations should already hold each group
    in close to its known shape; reconstructing them from maps that went
    through impose_on_maps() gives that. The bonds between a group and its
    disordered neighbours are whatever the reconstruction left, and
    disordered residues can end up overlapping a group. Relaxation
    (starling.minimizer.relax_conformations with rigid_groups), after
    move_out_of_rigid_groups(), deals with both.

    Parameters
    ----------
    coordinates : array-like
        Conformations in Angstroms, shape (n_frames, n_residues, 3) or
        (n_residues, 3) for a single conformation.
    groups : iterable of RigidGroup
        The rigid groups. They must not share residues.

    Returns
    -------
    np.ndarray
        The conformations with the groups built in, float64, same shape as
        coordinates. The input is not modified.

    Raises
    ------
    ValueError
        If the coordinates do not have shape (n_frames, n_residues, 3) or
        (n_residues, 3), contain non-finite values, or a group does not fit
        the sequence.
    """
    xyz = np.array(coordinates, dtype=np.float64)
    single_frame = xyz.ndim == 2
    if single_frame:
        xyz = xyz[None]
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"coordinates must have shape (n_frames, n_residues, 3) or (n_residues, 3), got {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates contain non-finite values")

    rigid_groups = validate_rigid_groups(groups, xyz.shape[1])
    if rigid_groups:
        # mirroring negates one axis, which swaps the handedness of everything
        # in the conformation without changing any distance
        xyz[left_handed_frames(xyz, rigid_groups), :, 0] *= -1.0
        for group in rigid_groups:
            xyz[:, group.indices] = _superimpose(group.coordinates, xyz[:, group.indices])[0]

    return xyz[0] if single_frame else xyz


def _overlapping_residues(xyz: np.ndarray, disordered: np.ndarray, group: RigidGroup, clearance: float) -> np.ndarray:
    """
    Find the disordered residues that sit inside the clearance of a rigid group.

    Parameters
    ----------
    xyz : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    disordered : np.ndarray
        Indices of the disordered residues, shape (n_disordered,).
    group : RigidGroup
        The rigid group.
    clearance : float
        Closest a disordered residue may be to a group residue, in Angstroms.

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_frames, n_disordered), True where a
        disordered residue is closer than clearance to a group residue at
        least CLEARANCE_MIN_SEPARATION away from it in sequence.
    """
    difference = xyz[:, disordered][:, :, None, :] - xyz[:, group.indices][:, None, :, :]
    distances = np.linalg.norm(difference, axis=-1)
    separation = np.abs(disordered[:, None] - group.indices[None, :])
    distances = np.where(separation >= CLEARANCE_MIN_SEPARATION, distances, np.inf)
    return np.asarray(distances.min(axis=2) < clearance)


def move_out_of_rigid_groups(
    coordinates: npt.ArrayLike,
    groups: Iterable[RigidGroup],
    clearance: float = DEFAULT_CLEARANCE,
) -> np.ndarray:
    """
    Move disordered residues that sit inside a rigid group out of it.

    Every disordered residue closer than clearance to a residue of a group
    is moved, MOVE_OUT_STEP at a time, along the ray from the group's
    centroid through the residue until it is clear. Residues are moved
    without regard to bonds, which can leave bonds several Angstroms long,
    so this is only for conformations that are relaxed afterwards. Moving
    along rays from one point keeps neighbours in the chain on the same
    side of the group, so the stretched bonds lie outside it and relaxation
    can pull them shut.

    Parameters
    ----------
    coordinates : array-like
        Conformations in Angstroms with the rigid groups already built in
        (see build_rigid_groups), shape (n_frames, n_residues, 3).
    groups : iterable of RigidGroup
        The rigid groups.
    clearance : float, optional
        Closest a disordered residue is left to a group residue more than
        two positions from it in sequence, in Angstroms. Default
        DEFAULT_CLEARANCE (5.5).

    Returns
    -------
    np.ndarray
        The conformations with overlapping disordered residues moved out,
        float64, shape (n_frames, n_residues, 3). The input is not modified.

    Raises
    ------
    ValueError
        If the coordinates do not have shape (n_frames, n_residues, 3), a
        group does not fit the sequence, or clearance is negative.

    Warns
    -----
    UserWarning
        If some residues still overlap a group after
        MOVE_OUT_MAX_ITERATIONS iterations, saying how many.
    """
    if clearance < 0:
        raise ValueError(f"clearance must be >= 0, got {clearance}")
    xyz = np.array(coordinates, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError(f"coordinates must have shape (n_frames, n_residues, 3), got {xyz.shape}")

    rigid_groups = validate_rigid_groups(groups, xyz.shape[1])
    disordered = np.flatnonzero(disordered_region_labels(rigid_groups, xyz.shape[1]) > 0)
    if not rigid_groups or len(disordered) == 0:
        return xyz

    n_overlapping = 0
    for _ in range(MOVE_OUT_MAX_ITERATIONS):
        n_overlapping = 0
        for group in rigid_groups:
            overlapping = _overlapping_residues(xyz, disordered, group, clearance)
            n_overlapping += int(overlapping.sum())
            if not overlapping.any():
                continue
            # unit vectors from the group's centroid through each disordered residue
            centroid = xyz[:, group.indices].mean(axis=1, keepdims=True)
            ray = xyz[:, disordered] - centroid
            ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), np.finfo(np.float64).eps)
            xyz[:, disordered] += MOVE_OUT_STEP * overlapping[..., None] * ray
        if n_overlapping == 0:
            break

    if n_overlapping > 0:
        warnings.warn(
            f"{n_overlapping} disordered residue(s) are still within {clearance} A of a rigid group after "
            f"{MOVE_OUT_MAX_ITERATIONS} moves of {MOVE_OUT_STEP} A; relaxation will have to separate them.",
            stacklevel=2,
        )
    return xyz
