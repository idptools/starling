"""
Tests for fraction_of_conformers: a constraint applied to only some of an ensemble.

The first tests need no model weights. They check that every constraint
takes and validates the argument, how a fraction is turned into a number of
conformers, and how split_conformers_by_constraint() divides an ensemble
into groups that share the same constraints.

The last tests run the real models (marked slow / requires_weights) and
check that generate() applies each constraint to the first so-many
conformers and to no others.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from starling.inference.constraints import (
    BondConstraint,
    Constraint,
    DistanceConstraint,
    HelicityConstraint,
    MultiConstraint,
    ReConstraint,
    RgConstraint,
    StericClashConstraint,
    StructureConstraint,
    describe_conformer_groups,
    split_conformers_by_constraint,
)
from starling.structure.helix import _superimpose

GB1_PDB = Path(__file__).parent / "structure_data" / "gb1_ca.pdb"

# mdtraj coordinates are in nanometres
NM_TO_ANGSTROM = 10.0

# an 85-residue disordered sequence, as in test_helix_guidance.py
SEQUENCE = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"
HELIX_REGION = (30, 50)

# Residues i and i+3 are 5.05 A apart in an ideal alpha-helix and 9 A or so
# apart in a disordered chain; a region averaging less than this is a helix
HELICAL_I_TO_I3_CUTOFF_A = 5.6


def every_constraint(**kwargs: Any) -> list[Constraint]:
    """
    One of each kind of constraint, made with the same keyword arguments.

    Parameters
    ----------
    **kwargs
        Keyword arguments every constraint is given.

    Returns
    -------
    list of Constraint
        A BondConstraint, StericClashConstraint, HelicityConstraint,
        StructureConstraint, DistanceConstraint, RgConstraint and ReConstraint.
    """
    return [
        BondConstraint(**kwargs),
        StericClashConstraint(**kwargs),
        HelicityConstraint(resid_start=5, resid_end=20, **kwargs),
        StructureConstraint.from_pdb(GB1_PDB, c_terminal="GSGSGSGSGS", **kwargs),
        DistanceConstraint(resid1=2, resid2=30, target=25.0, **kwargs),
        RgConstraint(target=20.0, **kwargs),
        ReConstraint(target=50.0, **kwargs),
    ]


def mean_i_to_i3_distance(coordinates: np.ndarray, region: tuple[int, int]) -> np.ndarray:
    """
    Mean distance between residues i and i+3 of a region, for every conformer.

    Parameters
    ----------
    coordinates : np.ndarray
        C-alpha coordinates in Angstroms, shape (n_conformers, n_residues, 3).
    region : (int, int)
        The region as (start, end) residue indices, 0-based with end exclusive.

    Returns
    -------
    np.ndarray
        The mean distance in Angstroms, shape (n_conformers,).
    """
    start, end = region
    block = coordinates[:, start:end]
    return np.linalg.norm(block[:, 3:] - block[:, :-3], axis=2).mean(axis=1)


# ---------------------------------------------------------------------------
# The argument
# ---------------------------------------------------------------------------


def test_every_constraint_takes_fraction_of_conformers_and_defaults_to_all():
    for constraint in every_constraint(verbose=False):
        assert constraint.fraction_of_conformers == 1.0
    for constraint in every_constraint(verbose=False, fraction_of_conformers=0.25):
        assert constraint.fraction_of_conformers == 0.25
        assert constraint.n_constrained_conformers(100) == 25


@pytest.mark.parametrize("fraction", [-0.1, 1.5, True, "0.5", None, float("nan")])
def test_fraction_of_conformers_must_be_a_number_from_0_to_1(fraction):
    with pytest.raises(ValueError, match="fraction_of_conformers"):
        RgConstraint(target=20.0, fraction_of_conformers=fraction)
    with pytest.raises(ValueError, match="fraction_of_conformers"):
        HelicityConstraint(resid_start=5, resid_end=20, fraction_of_conformers=fraction)


@pytest.mark.parametrize(
    "fraction, n_conformers, expected",
    [(0.0, 100, 0), (1.0, 100, 100), (0.2, 100, 20), (0.2, 16, 3), (0.25, 10, 3), (0.5, 3, 2), (0.1, 4, 0)],
)
def test_a_fraction_is_rounded_to_the_nearest_whole_conformer(fraction, n_conformers, expected):
    constraint = RgConstraint(target=20.0, fraction_of_conformers=fraction)
    assert constraint.n_constrained_conformers(n_conformers) == expected


# ---------------------------------------------------------------------------
# Dividing an ensemble into groups
# ---------------------------------------------------------------------------


def test_no_constraint_and_a_constraint_on_every_conformer_are_one_group():
    assert split_conformers_by_constraint(None, 50) == [(50, None)]

    constraint = RgConstraint(target=20.0)
    assert split_conformers_by_constraint(constraint, 50) == [(50, constraint)]

    # the MultiConstraint itself, not a copy: nothing changes for existing code
    multi = MultiConstraint([RgConstraint(target=20.0), ReConstraint(target=50.0)], verbose=False)
    groups = split_conformers_by_constraint(multi, 50)
    assert len(groups) == 1 and groups[0][0] == 50 and groups[0][1] is multi


def test_a_fraction_puts_the_constraint_on_the_first_conformers():
    constraint = HelicityConstraint(resid_start=5, resid_end=20, fraction_of_conformers=0.2)
    assert split_conformers_by_constraint(constraint, 100) == [(20, constraint), (80, None)]

    nobody = RgConstraint(target=20.0, fraction_of_conformers=0.0)
    assert split_conformers_by_constraint(nobody, 100) == [(100, None)]


def test_constraints_in_a_list_keep_their_own_fractions():
    helix = HelicityConstraint(resid_start=5, resid_end=20, fraction_of_conformers=0.2, verbose=False)
    size = RgConstraint(target=20.0, fraction_of_conformers=0.5, verbose=False)
    always = BondConstraint(verbose=False)
    with pytest.warns(UserWarning, match="applies its own schedule"):
        multi = MultiConstraint([helix, size, always], schedule="linear", verbose=False)

    # the MultiConstraints made for the groups do not repeat that warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        groups = split_conformers_by_constraint(multi, 100)

    assert [n_conformers for n_conformers, _ in groups] == [20, 30, 50]
    # the first conformers have everything, so the original is used as it is
    assert groups[0][1] is multi
    for (_, constraint), expected in zip(groups[1:], ([size, always], [always])):
        assert isinstance(constraint, MultiConstraint)
        assert constraint.constraints == expected
        # the smaller MultiConstraints guide as the original would
        assert constraint.schedule == "linear" and constraint.verbose is False

    assert describe_conformer_groups(groups).splitlines() == [
        "  conformers 0 to 19: HelicityConstraint, RgConstraint, BondConstraint",
        "  conformers 20 to 49: RgConstraint, BondConstraint",
        "  conformers 50 to 99: BondConstraint",
    ]


def test_two_constraints_with_the_same_fraction_share_their_conformers():
    multi = MultiConstraint(
        [RgConstraint(target=20.0, fraction_of_conformers=0.3), ReConstraint(target=50.0, fraction_of_conformers=0.3)],
        verbose=False,
    )
    groups = split_conformers_by_constraint(multi, 10)
    assert [n_conformers for n_conformers, _ in groups] == [3, 7]
    assert groups[0][1] is multi and groups[1][1] is None


def test_rounding_a_fraction_to_none_or_all_of_the_conformers_warns():
    with pytest.warns(UserWarning, match="applied to none"):
        groups = split_conformers_by_constraint(RgConstraint(target=20.0, fraction_of_conformers=0.1), 4)
    assert groups == [(4, None)]

    almost_all = RgConstraint(target=20.0, fraction_of_conformers=0.95)
    with pytest.warns(UserWarning, match="applied to all"):
        assert split_conformers_by_constraint(almost_all, 4) == [(4, almost_all)]

    # 0 and 1 mean what they say, so there is nothing to warn about
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        split_conformers_by_constraint(RgConstraint(target=20.0, fraction_of_conformers=0.0), 4)
        split_conformers_by_constraint(RgConstraint(target=20.0, fraction_of_conformers=1.0), 4)


def test_fractions_inside_a_nested_multiconstraint_are_refused():
    inner = MultiConstraint([RgConstraint(target=20.0, fraction_of_conformers=0.5)], verbose=False)
    outer = MultiConstraint([inner, BondConstraint()], verbose=False)
    with pytest.raises(ValueError, match="one list"):
        split_conformers_by_constraint(outer, 10)


# ---------------------------------------------------------------------------
# The real models
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_weights
@pytest.mark.parametrize("remove_errors", [False, True])
def test_a_helix_in_a_quarter_of_the_conformers(remove_errors):
    from starling import generate

    n_conformers = 12
    constraint = HelicityConstraint(*HELIX_REGION, fraction_of_conformers=0.25, verbose=False)
    ensemble = generate(
        SEQUENCE,
        conformations=n_conformers,
        constraint=constraint,
        return_structures=True,
        return_single_ensemble=True,
        remove_errors=remove_errors,
        seed=11,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
        verbose=False,
    )

    assert len(ensemble) == n_conformers
    assert ensemble.distance_maps().shape == (n_conformers, len(SEQUENCE), len(SEQUENCE))
    coordinates = ensemble.trajectory.traj.xyz.astype(np.float64) * NM_TO_ANGSTROM
    assert coordinates.shape == (n_conformers, len(SEQUENCE), 3)

    # the first three conformers have the helix and the other nine do not
    is_helical = mean_i_to_i3_distance(coordinates, HELIX_REGION) < HELICAL_I_TO_I3_CUTOFF_A
    assert is_helical.tolist() == [True] * 3 + [False] * 9

    # the two parts did not start from the same noise
    maps = ensemble.distance_maps()
    assert not np.allclose(maps[0], maps[3])


@pytest.mark.slow
@pytest.mark.requires_weights
def test_each_constraint_in_a_list_is_applied_to_its_own_fraction():
    from starling import generate

    n_conformers = 12
    target_rg_A = 15.0
    settings = dict(
        conformations=n_conformers,
        return_structures=True,
        return_single_ensemble=True,
        seed=11,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
        verbose=False,
    )
    ensemble = generate(
        SEQUENCE,
        constraint=[
            HelicityConstraint(*HELIX_REGION, fraction_of_conformers=0.25, verbose=False),
            RgConstraint(target=target_rg_A, fraction_of_conformers=0.5, verbose=False),
        ],
        **settings,
    )
    assert len(ensemble) == n_conformers

    coordinates = ensemble.trajectory.traj.xyz.astype(np.float64) * NM_TO_ANGSTROM
    is_helical = mean_i_to_i3_distance(coordinates, HELIX_REGION) < HELICAL_I_TO_I3_CUTOFF_A
    assert is_helical.tolist() == [True] * 3 + [False] * 9

    # the radius of gyration the constraint works on is that of the distance
    # maps: the first six conformers sit on the target, and the other six are
    # as large as this sequence is with no constraint (about 25 A)
    map_rg = np.sqrt((ensemble.distance_maps() ** 2).mean(axis=(1, 2)) / 2.0)
    assert np.abs(map_rg[:6] - target_rg_A).max() < 1.5
    assert map_rg[6:].mean() > target_rg_A + 5.0


@pytest.mark.slow
@pytest.mark.requires_weights
def test_a_folded_domain_in_half_of_the_conformers():
    from starling import generate

    n_conformers = 6
    constraint = StructureConstraint.from_pdb(
        GB1_PDB, c_terminal="GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSG", fraction_of_conformers=0.5, verbose=False
    )
    (group,) = constraint.rigid_groups()
    ensemble = generate(
        constraint.sequence,
        conformations=n_conformers,
        constraint=constraint,
        return_structures=True,
        return_single_ensemble=True,
        seed=11,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
        verbose=False,
    )
    assert len(ensemble) == n_conformers

    # RMSD of the domain's residues to the known structure, conformer by conformer
    coordinates = ensemble.trajectory.traj.xyz.astype(np.float64) * NM_TO_ANGSTROM
    _, squared_residual = _superimpose(group.coordinates, coordinates[:, group.indices])
    domain_rmsd = np.sqrt(squared_residual / len(group))

    # the first three conformers hold the folded domain; in the other three
    # the same residues are a disordered chain, many Angstroms from it
    assert domain_rmsd[:3].max() < 0.5
    assert domain_rmsd[3:].min() > 5.0

    # every conformer is an intact chain, whichever group it was made in
    bonds = np.linalg.norm(np.diff(coordinates, axis=1), axis=-1)
    assert np.abs(bonds - 3.81).max() < 1.5


@pytest.mark.slow
@pytest.mark.requires_weights
def test_a_fraction_of_one_changes_nothing():
    from starling import generate

    settings = dict(
        conformations=6,
        return_single_ensemble=True,
        seed=5,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
        verbose=False,
    )
    default = generate(SEQUENCE, constraint=RgConstraint(target=20.0, verbose=False), **settings)
    explicit = generate(
        SEQUENCE, constraint=RgConstraint(target=20.0, fraction_of_conformers=1.0, verbose=False), **settings
    )
    np.testing.assert_array_equal(default.distance_maps(), explicit.distance_maps())

    # and a fraction of zero is the same as no constraint at all
    nobody = generate(
        SEQUENCE, constraint=RgConstraint(target=20.0, fraction_of_conformers=0.0, verbose=False), **settings
    )
    unconstrained = generate(SEQUENCE, **settings)
    np.testing.assert_array_equal(nobody.distance_maps(), unconstrained.distance_maps())
