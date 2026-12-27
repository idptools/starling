"""
Building ideal alpha-helices into reconstructed 3D conformations.

STARLING's distance maps cannot hold the local geometry of an alpha-helix:
the VAE was trained on Mpipi-GG simulations, which have no helices, and a
true helix passed through it comes back with residues i and i+3 about 7.4 A
apart rather than 5.05 A. Guidance with HelicityConstraint therefore gives a
segment the length and thickness of a helix in the distance map, and the
helix itself is built here, in 3D.

Each helical region of a conformation is replaced by an ideal right-handed
alpha-helix (starling.utilities.helix_coordinates) superimposed on the
residues it replaces. Distance maps do not say which way a helix turns, so a
conformation is first mirrored if its helical regions are better matched by
left-handed helices; mirroring changes no distance.

References
----------
[1] Kabsch, W. (1976). A solution for the best rotation to relate two sets
    of vectors. Acta Cryst. A32, 922-923.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from numbers import Integral
from typing import Final

import numpy as np
import numpy.typing as npt

from starling.utilities import helix_coordinates

# Shortest region that is built as a helix. One turn of an alpha-helix is 3.6
# residues, and with fewer than four points the handedness of a region is
# undefined.
MIN_HELIX_RESIDUES: Final[int] = 4

HelicalRegion = tuple[int, int]


def validate_helical_regions(regions: Iterable[Sequence[int]], n_residues: int) -> list[HelicalRegion]:
    """
    Check a set of helical regions against a sequence and put them in order.

    Regions that overlap are merged into one helix. Regions that only touch
    (one ends where the next starts) are kept as separate helices.

    Parameters
    ----------
    regions : iterable of (int, int)
        Each region as (start, end) residue indices, 0-based with end
        exclusive, like a Python slice.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    list of (int, int)
        The regions sorted by start, with overlapping regions merged.

    Raises
    ------
    ValueError
        If a region is not a pair of integers, is empty, or does not lie
        within the sequence.
    """
    checked: list[HelicalRegion] = []
    for region in regions:
        if len(region) != 2 or not all(
            isinstance(index, Integral) and not isinstance(index, bool) for index in region
        ):
            raise ValueError(f"a helical region must be a (start, end) pair of integers, got {region!r}")
        start, end = int(region[0]), int(region[1])
        if start < 0 or end > n_residues or end <= start:
            raise ValueError(
                f"helical region ({start}, {end}) does not fit a sequence of {n_residues} residues. Indices are "
                f"0-based and end is exclusive, so 0 <= start < end <= {n_residues} is required."
            )
        checked.append((start, end))

    merged: list[HelicalRegion] = []
    for start, end in sorted(checked):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def buildable_helical_regions(regions: Iterable[Sequence[int]], n_residues: int) -> list[HelicalRegion]:
    """
    Validate helical regions and keep those long enough to build in 3D.

    Regions shorter than MIN_HELIX_RESIDUES (4) residues are left out, with a
    warning naming each one.

    Parameters
    ----------
    regions : iterable of (int, int)
        Each region as (start, end) residue indices, 0-based with end exclusive.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    list of (int, int)
        Sorted, merged regions of at least MIN_HELIX_RESIDUES residues.

    Raises
    ------
    ValueError
        If a region does not fit the sequence (see validate_helical_regions).
    """
    buildable = []
    for start, end in validate_helical_regions(regions, n_residues):
        if end - start < MIN_HELIX_RESIDUES:
            warnings.warn(
                f"Helical region ({start}, {end}) has fewer than {MIN_HELIX_RESIDUES} residues, which is less than "
                "one turn of a helix, so it is not built as a helix in the 3D structures.",
                stacklevel=2,
            )
            continue
        buildable.append((start, end))
    return buildable


def _superimpose(mobile: np.ndarray, targets: np.ndarray, reflect: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Superimpose one set of points on each of a batch of targets (Kabsch [1]).

    Parameters
    ----------
    mobile : np.ndarray
        Points to move, shape (n_points, 3).
    targets : np.ndarray
        Points to fit them to, shape (n_frames, n_points, 3).
    reflect : bool, optional
        If True, fit the mirror image of mobile instead (the best improper
        rotation). Default False, the best proper rotation.

    Returns
    -------
    tuple
        [0] np.ndarray: mobile superimposed on each target, shape
            (n_frames, n_points, 3).
        [1] np.ndarray: sum of squared distances left between the fitted
            points and each target, shape (n_frames,).
    """
    mobile_centered = mobile - mobile.mean(axis=0)
    target_centers = targets.mean(axis=1, keepdims=True)
    targets_centered = targets - target_centers

    # covariance between the mobile points and each target; the best rotation
    # comes from its singular value decomposition (Eq. 9-11 of [1])
    covariance = np.einsum("pi,fpj->fij", mobile_centered, targets_centered)
    left, _, right_transposed = np.linalg.svd(covariance)

    # sign that makes each transformation a proper rotation (determinant +1),
    # or an improper one (-1) when fitting the mirror image
    handedness = np.sign(np.linalg.det(left @ right_transposed))
    handedness[handedness == 0] = 1.0
    if reflect:
        handedness = -handedness
    left[:, :, -1] *= handedness[:, None]

    fitted = mobile_centered @ (left @ right_transposed) + target_centers
    residual = ((fitted - targets) ** 2).sum(axis=(1, 2))
    return fitted, residual


def left_handed_frames(coordinates: np.ndarray, regions: Sequence[HelicalRegion]) -> np.ndarray:
    """
    Find the conformations whose helical regions are closer to left-handed helices.

    For every region an ideal right-handed helix and its mirror image are
    superimposed on the region's residues. A conformation counts as
    left-handed if, summed over its regions, the mirror images fit better.

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    regions : sequence of (int, int)
        Helical regions as (start, end), 0-based with end exclusive, each at
        least MIN_HELIX_RESIDUES long.

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_frames,), True where the conformation is
        better matched by left-handed helices.
    """
    right_residual = np.zeros(len(coordinates))
    left_residual = np.zeros(len(coordinates))
    for start, end in regions:
        ideal = helix_coordinates(end - start)
        right_residual += _superimpose(ideal, coordinates[:, start:end])[1]
        left_residual += _superimpose(ideal, coordinates[:, start:end], reflect=True)[1]
    return left_residual < right_residual


def build_helices(coordinates: npt.ArrayLike, regions: Iterable[Sequence[int]], mirror: bool = True) -> np.ndarray:
    """
    Replace regions of a set of conformations with ideal right-handed alpha-helices.

    For each conformation:

    1. If its helical regions are better matched by left-handed helices, the
       whole conformation is mirrored (which changes no distance), unless
       mirror is False.
    2. Working from the N-terminus, each region is replaced by an ideal
       helix superimposed on the residues it replaces.
    3. The residues before the helix are shifted rigidly by however far the
       helix's first residue moved, and the residues after it by however far
       its last residue moved. This keeps the bonds into and out of the
       helix exactly as they were, at the cost of moving the two flanks
       relative to one another by about the misfit of the helix (an Angstrom
       or two for a region guided by HelicityConstraint).

    Bonds inside each helix are the ideal helix's (3.83 A). Nothing checks for
    overlaps between a helix and the rest of the chain; relaxation
    (starling.minimizer.relax_conformations with helical_regions) deals with
    those.

    Parameters
    ----------
    coordinates : array-like
        Conformations in Angstroms, shape (n_frames, n_residues, 3) or
        (n_residues, 3) for a single conformation.
    regions : iterable of (int, int)
        Helical regions as (start, end) residue indices, 0-based with end
        exclusive. Overlapping regions are merged, and regions shorter than
        MIN_HELIX_RESIDUES (4) are skipped with a warning.
    mirror : bool, optional
        Whether a conformation may be mirrored to make its helical regions
        right-handed. Pass False if something else in the conformations
        already fixes their handedness (a folded domain, see
        starling.structure.rigid_groups); a right-handed helix is then
        built onto each region whichever way it turned. Default True.

    Returns
    -------
    np.ndarray
        The conformations with helices built in, float64, same shape as
        coordinates. The input is not modified.

    Raises
    ------
    ValueError
        If the coordinates do not have shape (n_frames, n_residues, 3) or
        (n_residues, 3), contain non-finite values, or a region does not fit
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

    helical_regions = buildable_helical_regions(regions, xyz.shape[1])
    if not helical_regions:
        return xyz[0] if single_frame else xyz

    if mirror:
        # mirroring negates one axis, which turns every left-handed helix in the
        # conformation into a right-handed one without changing any distance
        xyz[left_handed_frames(xyz, helical_regions), :, 0] *= -1.0

    for start, end in helical_regions:
        replaced = xyz[:, start:end].copy()
        helix, _ = _superimpose(helix_coordinates(end - start), replaced)
        xyz[:, start:end] = helix
        xyz[:, :start] += helix[:, :1] - replaced[:, :1]
        xyz[:, end:] += helix[:, -1:] - replaced[:, -1:]

    return xyz[0] if single_frame else xyz
