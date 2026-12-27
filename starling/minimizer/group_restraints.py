"""
Harmonic restraints that hold groups of residues at known distances from one another.

Mpipi-GG knows nothing about folded structure. Its Wang-Frenkel wall keeps
residues further apart than they sit in an alpha-helix or a folded domain,
and the restraints that hold a conformation's global shape
(starling.minimizer.restraints) leave pairs closer than four residues apart
to the force field. Relaxing a helix or a domain under Mpipi-GG alone
therefore pulls it apart.

For every group of residues that is to keep a known shape (an alpha-helix,
or a folded domain taken from a PDB structure) we instead

* switch off the non-bonded Mpipi-GG terms between residues of the same
  group (see group_excluded_pairs() and starling.minimizer.forcefield.MpipiGG), and
* hold every pair of residues in the group two or more positions apart in
  sequence at its reference distance with a harmonic restraint:

      U_ij = (k_pair / 2) (r_ij - r0_ij)^2

Bonds inside a group are left to the force field's own bond term. As in
starling.minimizer.restraints, the stiffness per pair is normalised by the
number of restraint partners each residue has,

    k_pair = force_constant / (n_group - 1)

so force_constant sets the stiffness holding one residue in place whatever
the size of the group.

Distance restraints cannot tell a structure from its mirror image, so every
group must already have the right handedness when relaxation starts (see
starling.structure.helix.build_helices and
starling.structure.rigid_groups.build_rigid_groups).

Holding folded domains this way is part of the experimental
StructureConstraint (see starling.inference.constraints); holding helices
is not experimental.

Units are Angstroms, kJ/mol and kJ/mol/Angstrom throughout.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import torch

from starling.minimizer.forcefield import forces_from_pair_derivatives, pairwise_distances
from starling.minimizer.parameters import BOND_FORCE_CONSTANT

# Stiffness holding each residue of a group in place, in kJ mol^-1 A^-2, as a
# multiple of the Mpipi-GG bond force constant. Chosen empirically on a
# 20-residue helix in an 85-residue chain, after the default 250 steps of
# thermalization at 300 K: at 1x the bond force constant, residues i and i+3
# averaged 5.29 A (5.05 A in an ideal helix) and came as close as 3.6 A; at 5x
# they averaged 5.08 A, the helix's distances were within 0.2 A (RMSD) of
# ideal and the bonds into and out of the helix were not strained (3.9 +/- 0.2
# A); 10x gained little (0.15 A) for more minimization steps. At 5x the
# stiffest vibration a group residue can have, of angular frequency about
# sqrt(2 k / m) = 27 ps^-1 for 110 g/mol beads, is still well resolved by the
# 0.02 ps Langevin step. The same stiffness holds ubiquitin (76 residues,
# PDB 1UBQ) within 0.3 A (C-alpha RMSD) of its crystal structure.
GROUP_FORCE_CONSTANT_IN_BONDS: Final[float] = 5.0
DEFAULT_GROUP_FORCE_CONSTANT: Final[float] = GROUP_FORCE_CONSTANT_IN_BONDS * BOND_FORCE_CONSTANT

# Pairs at least this far apart in sequence are restrained; bonded neighbours
# are left to the force field's bond term
GROUP_MIN_SEPARATION: Final[int] = 2


def group_excluded_pairs(index_groups: Sequence[np.ndarray], n_residues: int) -> np.ndarray:
    """
    Residue pairs whose non-bonded Mpipi-GG terms the group restraints replace.

    Parameters
    ----------
    index_groups : sequence of np.ndarray
        The residue indices (0-based) of each group.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_residues, n_residues), True for every pair
        of residues in the same group.
    """
    excluded = np.zeros((n_residues, n_residues), dtype=bool)
    for indices in index_groups:
        excluded[np.ix_(indices, indices)] = True
    return excluded


class GroupRestraints:
    """
    Harmonic restraints holding groups of residues at reference distances.

    Attributes
    ----------
    index_groups : list of np.ndarray
        The residue indices (0-based, increasing) of each group.

    force_constants : list of float
        Stiffness holding each residue of each group in place in
        kJ mol^-1 A^-2 (see module docstring).

    n_residues : int
        Number of residues in the sequence.
    """

    def __init__(
        self,
        index_groups: Sequence[np.ndarray],
        reference_distances: Sequence[np.ndarray],
        n_residues: int,
        force_constants: Sequence[float],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Set up group restraints for a sequence.

        Parameters
        ----------
        index_groups : sequence of np.ndarray
            The residue indices (0-based, strictly increasing) of each
            group. Groups must not share residues, and each needs more than
            GROUP_MIN_SEPARATION residues (so that it holds a restrained pair).

        reference_distances : sequence of np.ndarray
            For each group, the distances its residues are held at in
            Angstroms, shape (n_group, n_group).

        n_residues : int
            Number of residues in the sequence.

        force_constants : sequence of float
            For each group, the stiffness holding each of its residues in
            place in kJ mol^-1 A^-2.

        device : str or torch.device, optional
            Device to hold the references on. Default 'cpu'.

        dtype : torch.dtype, optional
            Floating point type. Default torch.float64.

        Raises
        ------
        ValueError
            If the three sequences differ in length, a group does not fit
            the sequence, is too small, shares a residue with another group
            or does not match its reference distances, or a force constant
            is negative.
        """
        if not len(index_groups) == len(reference_distances) == len(force_constants):
            raise ValueError("index_groups, reference_distances and force_constants must be the same length")

        claimed = np.zeros(n_residues, dtype=bool)
        for indices, reference, force_constant in zip(index_groups, reference_distances, force_constants):
            if force_constant < 0:
                raise ValueError(f"force constants must be >= 0, got {force_constant}")
            if len(indices) <= GROUP_MIN_SEPARATION or indices[0] < 0 or indices[-1] >= n_residues:
                raise ValueError(
                    f"a restrained group must hold more than {GROUP_MIN_SEPARATION} residues and lie within a "
                    f"sequence of {n_residues} residues"
                )
            if (np.diff(indices) <= 0).any() or claimed[indices].any():
                raise ValueError("the residue indices of a restrained group must increase and not be in another group")
            if np.shape(reference) != (len(indices), len(indices)):
                raise ValueError(
                    f"a group of {len(indices)} residues needs reference distances of shape "
                    f"({len(indices)}, {len(indices)}), got {np.shape(reference)}"
                )
            claimed[indices] = True

        # copies, so the tensors made from them below never share memory with a caller's (read-only) arrays
        self.index_groups: list[np.ndarray] = [np.array(indices, dtype=np.int64) for indices in index_groups]
        self.force_constants: list[float] = [float(force_constant) for force_constant in force_constants]
        self.n_residues: int = int(n_residues)

        # per group: where its residues are, the reference distances, which
        # pairs are restrained, and the stiffness of each of those pairs
        self._reference_arrays: list[np.ndarray] = [np.asarray(reference) for reference in reference_distances]
        self._indices: list[torch.Tensor] = []
        self._references: list[torch.Tensor] = []
        self._masks: list[torch.Tensor] = []
        self._pair_force_constants: list[float] = []
        for indices, reference, force_constant in zip(self.index_groups, self._reference_arrays, self.force_constants):
            separation = np.abs(np.subtract.outer(indices, indices))
            self._indices.append(torch.as_tensor(indices, device=device))
            self._references.append(torch.as_tensor(reference, dtype=dtype, device=device))
            self._masks.append(torch.as_tensor(separation >= GROUP_MIN_SEPARATION, device=device))
            self._pair_force_constants.append(force_constant / (len(indices) - 1))

    # .........................................................................
    #
    def excluded_pairs(self) -> np.ndarray:
        """
        Residue pairs whose non-bonded Mpipi-GG terms these restraints replace.

        Returns
        -------
        np.ndarray
            Boolean array of shape (n_residues, n_residues), True for every
            pair of residues in the same group.
        """
        return group_excluded_pairs(self.index_groups, self.n_residues)

    # .........................................................................
    #
    def impose_on_reference(self, reference_distances: np.ndarray) -> np.ndarray:
        """
        Write each group's reference distances into reference distance maps.

        The restraints that hold a conformation's global shape would
        otherwise hold each group to whatever its block of the reference
        map says, which works against the group restraints.

        Parameters
        ----------
        reference_distances : np.ndarray
            Reference distance maps in Angstroms, shape
            (n_frames, n_residues, n_residues).

        Returns
        -------
        np.ndarray
            A copy of the maps with every group's block replaced by its
            reference distances.
        """
        imposed = np.array(reference_distances, copy=True)
        for indices, reference in zip(self.index_groups, self._reference_arrays):
            rows, columns = np.ix_(indices, indices)
            imposed[:, rows, columns] = reference
        return imposed

    # .........................................................................
    #
    def _group_terms(
        self, coordinates: torch.Tensor, group_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Centred coordinates, distances and signed deviations for one group."""
        group = coordinates.index_select(1, self._indices[group_index])
        group = group - group.mean(dim=1, keepdim=True)
        # the diagonal is clamped away from zero so forces_from_pair_derivatives
        # never divides by it; the mask zeroes its (and the bonds') deviation
        distances = pairwise_distances(group).clamp_min(torch.finfo(group.dtype).eps)
        deviation = torch.where(self._masks[group_index], distances - self._references[group_index], 0.0)
        return group, distances, deviation

    # .........................................................................
    #
    def forces(self, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Restraint forces on every bead.

        Parameters
        ----------
        coordinates : torch.Tensor
            Bead positions in Angstroms, shape (batch, n_residues, 3).

        Returns
        -------
        torch.Tensor
            Forces in kJ/mol/Angstrom, shape (batch, n_residues, 3); zero for
            residues outside every group.
        """
        forces = torch.zeros_like(coordinates)
        for group_index, indices in enumerate(self._indices):
            group, distances, deviation = self._group_terms(coordinates, group_index)
            dudr = self._pair_force_constants[group_index] * deviation
            # groups share no residues, so each one writes its own rows
            forces[:, indices] = forces_from_pair_derivatives(group, distances, dudr)
        return forces

    # .........................................................................
    #
    def energy(self, coordinates: torch.Tensor) -> torch.Tensor:
        """
        Restraint energy of every conformation.

        Parameters
        ----------
        coordinates : torch.Tensor
            Bead positions in Angstroms, shape (batch, n_residues, 3).

        Returns
        -------
        torch.Tensor
            Energy in kJ/mol, shape (batch,).
        """
        energy = torch.zeros(coordinates.shape[0], dtype=coordinates.dtype, device=coordinates.device)
        for group_index in range(len(self._indices)):
            _, _, deviation = self._group_terms(coordinates, group_index)
            # every pair appears twice in the full matrix
            energy = energy + 0.25 * self._pair_force_constants[group_index] * (deviation**2).sum(dim=(1, 2))
        return energy
