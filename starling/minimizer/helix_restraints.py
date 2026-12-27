"""
Harmonic restraints that hold regions of a conformation in an alpha-helix.

Mpipi-GG has no helices. Its Wang-Frenkel wall keeps residues i and i+3
further apart than the 5.05 A they sit at in an alpha-helix, and the
restraints that hold a conformation's global shape
(starling.minimizer.restraints) leave pairs closer than four residues apart
to the force field. Relaxing a helix under Mpipi-GG alone therefore pulls it
apart.

Each helical region is instead held as a group of residues at ideal
alpha-helix distances, with the non-bonded Mpipi-GG terms between its
residues switched off; starling.minimizer.group_restraints describes how.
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

from starling.minimizer.group_restraints import (
    DEFAULT_GROUP_FORCE_CONSTANT,
    GROUP_FORCE_CONSTANT_IN_BONDS,
    GROUP_MIN_SEPARATION,
    GroupRestraints,
    group_excluded_pairs,
)
from starling.utilities import helix_dm

# Stiffness holding each helix residue in place, and the closest pairs in
# sequence that are restrained: those of any group of residues held at known
# distances (see starling.minimizer.group_restraints, where they were chosen
# on a helix)
HELIX_FORCE_CONSTANT_IN_BONDS: Final[float] = GROUP_FORCE_CONSTANT_IN_BONDS
DEFAULT_HELIX_FORCE_CONSTANT: Final[float] = DEFAULT_GROUP_FORCE_CONSTANT
HELIX_MIN_SEPARATION: Final[int] = GROUP_MIN_SEPARATION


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
    return group_excluded_pairs([np.arange(start, end) for start, end in regions], n_residues)


class HelixRestraints(GroupRestraints):
    """
    Harmonic restraints holding helical regions at ideal alpha-helix distances.

    Attributes
    ----------
    regions : list of (int, int)
        Helical regions as (start, end) residue indices, 0-based with end
        exclusive.

    force_constant : float
        Stiffness holding each helix residue in place in kJ mol^-1 A^-2 (see
        starling.minimizer.group_restraints).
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
        self.force_constant: float = float(force_constant)
        super().__init__(
            index_groups=[np.arange(start, end) for start, end in self.regions],
            reference_distances=[helix_dm(end - start) for start, end in self.regions],
            n_residues=n_residues,
            force_constants=[self.force_constant] * len(self.regions),
            device=device,
            dtype=dtype,
        )
