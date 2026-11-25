"""
Harmonic restraints that hold regions of a conformation in an alpha-helix.

Mpipi-GG has no helices. Its Wang-Frenkel wall keeps residues i and i+3
further apart than the 5.05 A they sit at in an alpha-helix, and the
restraints that hold a conformation's global shape
(starling.minimizer.restraints) leave pairs closer than four residues apart
to the force field. Relaxing a helix under Mpipi-GG alone therefore pulls it
apart.

For every helical region we instead

* switch off the non-bonded Mpipi-GG terms between residues of the same
  helix (see helix_excluded_pairs() and starling.minimizer.forcefield.MpipiGG), and
* hold every pair of residues in the helix two or more positions apart at
  its ideal alpha-helix distance with a harmonic restraint:

      U_ij = (k_pair / 2) (r_ij - r0_ij)^2

Bonds inside a helix are left to the force field's own bond term. As in
starling.minimizer.restraints, the stiffness per pair is normalised by the
number of restraint partners each residue has,

    k_pair = force_constant / (n_helix - 1)

so force_constant sets the stiffness holding one residue in place whatever
the length of the helix.

Distance restraints cannot tell a right-handed helix from a left-handed one,
so the region must already be a right-handed helix when relaxation starts
(see starling.structure.helix.build_helices).

Units are Angstroms, kJ/mol and kJ/mol/Angstrom throughout.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import torch

from starling.minimizer.forcefield import forces_from_pair_derivatives, pairwise_distances
from starling.minimizer.parameters import BOND_FORCE_CONSTANT
from starling.utilities import helix_dm

# Stiffness holding each helix residue in place, in kJ mol^-1 A^-2, as a
# multiple of the Mpipi-GG bond force constant. Chosen empirically on a
# 20-residue helix in an 85-residue chain, after the default 250 steps of
# thermalization at 300 K: at 1x the bond force constant, residues i and i+3
# averaged 5.29 A (5.05 A in an ideal helix) and came as close as 3.6 A; at 5x
# they averaged 5.08 A, the helix's distances were within 0.2 A (RMSD) of
# ideal and the bonds into and out of the helix were not strained (3.9 +/- 0.2
# A); 10x gained little (0.15 A) for more minimization steps. At 5x the
# stiffest vibration a helix residue can have, of angular frequency about
# sqrt(2 k / m) = 27 ps^-1 for 110 g/mol beads, is still well resolved by the
# 0.02 ps Langevin step.
HELIX_FORCE_CONSTANT_IN_BONDS: Final[float] = 5.0
DEFAULT_HELIX_FORCE_CONSTANT: Final[float] = HELIX_FORCE_CONSTANT_IN_BONDS * BOND_FORCE_CONSTANT

# Pairs at least this far apart in sequence are restrained; bonded neighbours
# are left to the force field's bond term
HELIX_MIN_SEPARATION: Final[int] = 2


def helix_excluded_pairs(regions: Sequence[tuple[int, int]], n_residues: int) -> np.ndarray:
    """
    Residue pairs whose non-bonded Mpipi-GG terms the helix restraints replace.

    Parameters
    ----------
    regions : sequence of (int, int)
        Helical regions as (start, end) residue indices, 0-based with end
        exclusive.
    n_residues : int
        Number of residues in the sequence.

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_residues, n_residues), True for every pair
        of residues in the same helix.
    """
    excluded = np.zeros((n_residues, n_residues), dtype=bool)
    for start, end in regions:
        excluded[start:end, start:end] = True
    return excluded


class HelixRestraints:
    """
    Harmonic restraints holding helical regions at ideal alpha-helix distances.

    Attributes
    ----------
    regions : list of (int, int)
        Helical regions as (start, end) residue indices, 0-based with end
        exclusive.

    force_constant : float
        Stiffness holding each helix residue in place in kJ mol^-1 A^-2 (see
        module docstring).
    """

    def __init__(
        self,
        regions: Sequence[tuple[int, int]],
        n_residues: int,
        force_constant: float = DEFAULT_HELIX_FORCE_CONSTANT,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Set up helix restraints for a sequence.

        Parameters
        ----------
        regions : sequence of (int, int)
            Helical regions as (start, end) residue indices, 0-based with end
            exclusive. They must not overlap, and each needs at least three
            residues (so that it contains a restrained pair); see
            starling.structure.helix.buildable_helical_regions.

        n_residues : int
            Number of residues in the sequence.

        force_constant : float, optional
            Stiffness holding each helix residue in place in kJ mol^-1 A^-2.
            Default DEFAULT_HELIX_FORCE_CONSTANT.

        device : str or torch.device, optional
            Device to hold the references on. Default 'cpu'.

        dtype : torch.dtype, optional
            Floating point type. Default torch.float64.

        Raises
        ------
        ValueError
            If a region does not fit the sequence, is too short, overlaps
            another, or the force constant is negative.
        """
        if force_constant < 0:
            raise ValueError(f"force_constant must be >= 0, got {force_constant}")

        previous_end = 0
        for start, end in sorted(regions):
            if start < previous_end or end > n_residues or end - start <= HELIX_MIN_SEPARATION:
                raise ValueError(
                    f"helical region ({start}, {end}) must lie within a sequence of {n_residues} residues, hold more "
                    f"than {HELIX_MIN_SEPARATION} residues and not overlap another region"
                )
            previous_end = end

        self.regions: list[tuple[int, int]] = sorted((int(start), int(end)) for start, end in regions)
        self.n_residues: int = int(n_residues)
        self.force_constant: float = float(force_constant)

        # per region: the ideal distances, which pairs are restrained, and the
        # stiffness of each of those pairs
        self._references: list[torch.Tensor] = []
        self._masks: list[torch.Tensor] = []
        self._pair_force_constants: list[float] = []
        for start, end in self.regions:
            n_helix = end - start
            separation = np.abs(np.subtract.outer(np.arange(n_helix), np.arange(n_helix)))
            self._references.append(torch.as_tensor(helix_dm(n_helix), dtype=dtype, device=device))
            self._masks.append(torch.as_tensor(separation >= HELIX_MIN_SEPARATION, device=device))
            self._pair_force_constants.append(self.force_constant / (n_helix - 1))

    # .........................................................................
    #
    def impose_on_reference(self, reference_distances: np.ndarray) -> np.ndarray:
        """
        Write ideal helix distances into the helical regions of reference maps.

        The restraints that hold a conformation's global shape would
        otherwise hold each helix to whatever its region of the reference
        map says, which works against the helix restraints.

        Parameters
        ----------
        reference_distances : np.ndarray
            Reference distance maps in Angstroms, shape
            (n_frames, n_residues, n_residues).

        Returns
        -------
        np.ndarray
            A copy of the maps with every helical region's block replaced by
            ideal alpha-helix distances.
        """
        imposed = np.array(reference_distances, copy=True)
        for start, end in self.regions:
            imposed[:, start:end, start:end] = helix_dm(end - start)
        return imposed

    # .........................................................................
    #
    def _region_terms(
        self, coordinates: torch.Tensor, region_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Centred coordinates, distances and signed deviations for one region."""
        start, end = self.regions[region_index]
        helix = coordinates[:, start:end]
        helix = helix - helix.mean(dim=1, keepdim=True)
        # the diagonal is clamped away from zero so forces_from_pair_derivatives
        # never divides by it; the mask zeroes its (and the bonds') deviation
        distances = pairwise_distances(helix).clamp_min(torch.finfo(helix.dtype).eps)
        deviation = torch.where(self._masks[region_index], distances - self._references[region_index], 0.0)
        return helix, distances, deviation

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
            residues outside every helix.
        """
        forces = torch.zeros_like(coordinates)
        for region_index, (start, end) in enumerate(self.regions):
            helix, distances, deviation = self._region_terms(coordinates, region_index)
            dudr = self._pair_force_constants[region_index] * deviation
            forces[:, start:end] = forces_from_pair_derivatives(helix, distances, dudr)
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
        for region_index in range(len(self.regions)):
            _, _, deviation = self._region_terms(coordinates, region_index)
            # every pair appears twice in the full matrix
            energy = energy + 0.25 * self._pair_force_constants[region_index] * (deviation**2).sum(dim=(1, 2))
        return energy
