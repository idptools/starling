"""
Tests for generating ensembles around folded domains with known coordinates.

Most of these use a small real domain (the 56-residue B1 domain of protein G,
C-alpha atoms only, in structure_data/gb1_ca.pdb), synthetic chains and
stand-in models, so they are fast and never need model weights. They check
that

* a StructureTemplate is read correctly from a PDB file, with tails, loops
  and separate domains, and that anything wrong with the file is reported;
* rigid groups are validated, written into distance maps, built into
  conformations with the right handedness, and cleared of overlapping
  disordered residues;
* the restraints that hold a group, and the pair mask on the global-shape
  restraints, give the forces they should;
* relaxation with rigid_groups keeps a domain that Mpipi-GG alone pulls
  apart, and keeps the chain connected to it;
* StructureConstraint's loss, guidance and sequence checks behave.

The final test runs the real models and is marked slow / requires_weights.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from starling.inference import generation
from starling.inference.constraints import (
    DEFAULT_STRUCTURE_ITERATIONS,
    DISTANCE_MAP_SIZE,
    HelicityConstraint,
    MultiConstraint,
    RgConstraint,
    StructureConstraint,
)
from starling.minimizer import DistanceRestraints, relax_conformations
from starling.minimizer.group_restraints import GroupRestraints, group_excluded_pairs
from starling.structure.helix import _superimpose, build_helices
from starling.structure.helix import left_handed_frames as left_handed_helices
from starling.structure.rigid_groups import (
    DEFAULT_CLEARANCE,
    MIN_RIGID_GROUP_RESIDUES,
    RigidGroup,
    build_rigid_groups,
    disordered_region_labels,
    impose_on_maps,
    left_handed_frames,
    move_out_of_rigid_groups,
    validate_rigid_groups,
)
from starling.structure.template import (
    ADDED_RESIDUE,
    MAX_BONDED_CA_DISTANCE,
    StructureTemplate,
    structure_template_from_pdb,
)
from starling.utilities import helix_coordinates

GB1_PDB = Path(__file__).parent / "structure_data" / "gb1_ca.pdb"
GB1_SEQUENCE = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"

# disordered tails added to the domain: glycine/serine-rich with a few charges
N_TAIL = "MSDNGSEQKPSGRDEGSSPKTEESG"
C_TAIL = "GSPEKSSGDRTQEGSNKPAAPSGESGDKNQ"

# Mpipi-GG bond length in Angstroms, used to build synthetic chains
BOND_LENGTH_A = 3.81


class IdentityDecoder:
    """VAE stand-in whose decoded distance maps are the latents themselves."""

    device = torch.device("cpu")

    @staticmethod
    def decode(latents):
        return latents


def gb1_template(**kwargs) -> StructureTemplate:
    """GB1 with the two test tails (or whatever else is asked for)."""
    kwargs.setdefault("n_terminal", N_TAIL)
    kwargs.setdefault("c_terminal", C_TAIL)
    return structure_template_from_pdb(GB1_PDB, **kwargs)


def random_chain(n_frames: int, n_residues: int, seed: int) -> np.ndarray:
    """Build random-walk chains with Mpipi-GG bond lengths, in Angstroms."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n_frames, n_residues, 3))
    steps *= BOND_LENGTH_A / np.linalg.norm(steps, axis=-1, keepdims=True)
    return np.cumsum(steps, axis=1)


def distance_maps(coordinates: np.ndarray) -> np.ndarray:
    """Pairwise distance maps of coordinates with shape (n_frames, n, 3)."""
    return np.linalg.norm(coordinates[:, :, None] - coordinates[:, None], axis=-1)


def group_rmsd(coordinates: np.ndarray, group: RigidGroup) -> np.ndarray:
    """Per-frame C-alpha RMSD (Angstroms) of a group's residues from its known coordinates, after superposition."""
    _, residual = _superimpose(group.coordinates, coordinates[:, group.indices])
    return np.sqrt(residual / len(group))


def chains_with_domain(template: StructureTemplate, n_frames: int, seed: int) -> np.ndarray:
    """
    Random-walk tails joined to the template's (single) domain, in Angstroms.

    Each tail is a random walk that starts one bond away from the domain's
    terminus, so every bond is 3.81 A but the tails may run through the domain.
    """
    group = template.rigid_groups[0]
    n_residues = len(template.sequence)
    first, last = int(group.indices[0]), int(group.indices[-1])
    xyz = np.zeros((n_frames, n_residues, 3))
    xyz[:, group.indices] = group.coordinates
    n_tail = random_chain(n_frames, first, seed)
    c_tail = random_chain(n_frames, n_residues - last - 1, seed + 1)
    # the walks start one step from the origin; reverse the N-terminal one so it ends at the domain
    xyz[:, :first] = group.coordinates[0] + n_tail[:, ::-1]
    xyz[:, last + 1 :] = group.coordinates[-1] + c_tail
    return xyz


# ---------------------------------------------------------------------------
# Templates from PDB files
# ---------------------------------------------------------------------------


def test_template_from_pdb_reads_sequence_and_coordinates():
    template = structure_template_from_pdb(GB1_PDB)
    assert template.sequence == GB1_SEQUENCE
    assert template.residue_numbers == tuple(range(1, 57))
    assert template.disordered_regions() == []

    (group,) = template.rigid_groups
    np.testing.assert_array_equal(group.indices, np.arange(56))
    # the first and last C-alpha atoms of model 1 of 2GB1, in Angstroms
    np.testing.assert_allclose(group.coordinates[0], [-13.296, 0.028, 3.924], atol=1e-3)
    np.testing.assert_allclose(group.coordinates[-1], [10.556, -1.553, -4.826], atol=1e-3)
    # consecutive C-alpha atoms are one peptide bond apart
    bonds = np.diagonal(group.reference_distances(), 1)
    assert bonds.min() > 3.7 and bonds.max() < 3.9


def test_template_adds_tails_and_loops_around_the_structure():
    loop = "GSGSEGKPSD"
    template = gb1_template(loops={10: loop})
    assert template.sequence == N_TAIL + GB1_SEQUENCE[:10] + loop + GB1_SEQUENCE[10:] + C_TAIL

    loop_start = len(N_TAIL) + 10
    domain_end = len(N_TAIL) + len(GB1_SEQUENCE) + len(loop)
    assert template.disordered_regions() == [
        (0, len(N_TAIL)),
        (loop_start, loop_start + len(loop)),
        (domain_end, len(template.sequence)),
    ]

    # one rigid group, split in two by the loop
    (group,) = template.rigid_groups
    assert len(group) == 56
    assert template.index_of(1) == len(N_TAIL)
    assert template.index_of(10) == loop_start - 1
    assert template.index_of(11) == loop_start + len(loop)
    np.testing.assert_array_equal(template.structured_residues(), group.indices)
    assert template.residue_numbers.count(ADDED_RESIDUE) == len(N_TAIL) + len(loop) + len(C_TAIL)
    with pytest.raises(ValueError, match="no residue numbered"):
        template.index_of(ADDED_RESIDUE)


def test_template_domains_are_separate_rigid_groups_and_the_rest_is_disordered():
    template = structure_template_from_pdb(GB1_PDB, domains=[(1, 20), (30, 56)])
    first, second = template.rigid_groups
    np.testing.assert_array_equal(first.indices, np.arange(0, 20))
    np.testing.assert_array_equal(second.indices, np.arange(29, 56))
    # residues 21-29 of the structure keep their place in the sequence but are disordered
    assert template.sequence == GB1_SEQUENCE
    assert template.disordered_regions() == [(20, 29)]

    with pytest.raises(ValueError, match="overlaps"):
        structure_template_from_pdb(GB1_PDB, domains=[(1, 20), (20, 56)])
    with pytest.raises(ValueError, match="at least"):
        structure_template_from_pdb(GB1_PDB, domains=[(1, 3)])
    with pytest.raises(ValueError, match="first <= last"):
        structure_template_from_pdb(GB1_PDB, domains=[(20, 1)])


def test_template_reports_problems_with_what_it_is_given(tmp_path):
    with pytest.raises(ValueError, match="no chain 'B'"):
        structure_template_from_pdb(GB1_PDB, chain="B")
    with pytest.raises(ValueError, match="canonical"):
        structure_template_from_pdb(GB1_PDB, n_terminal="MSXG")
    with pytest.raises(ValueError, match="canonical"):
        structure_template_from_pdb(GB1_PDB, loops={10: "gsgs"})
    with pytest.raises(ValueError, match="does not have"):
        structure_template_from_pdb(GB1_PDB, loops={99: "GSGS"})
    with pytest.raises(ValueError, match="c_terminal"):
        structure_template_from_pdb(GB1_PDB, loops={56: "GSGS"})
    with pytest.raises(ValueError, match="at most"):
        structure_template_from_pdb(GB1_PDB, c_terminal="G" * 400)

    lines = GB1_PDB.read_text().splitlines()
    atoms = [line for line in lines if line.startswith("ATOM")]

    # residues 21-25 missing: the chain cannot be joined without their sequence
    broken = tmp_path / "broken.pdb"
    broken.write_text("\n".join(atoms[:20] + atoms[25:]) + "\nEND\n")
    with pytest.raises(ValueError, match="residues 20 and 26 are .* too far to be bonded"):
        structure_template_from_pdb(broken)
    rebuilt = structure_template_from_pdb(broken, loops={20: GB1_SEQUENCE[20:25]})
    assert rebuilt.sequence == GB1_SEQUENCE
    assert rebuilt.disordered_regions() == [(20, 25)]
    assert len(rebuilt.rigid_groups[0]) == 51

    # a selenomethionine in place of the first residue
    modified = tmp_path / "modified.pdb"
    modified.write_text("\n".join([atoms[0].replace("MET", "MSE")] + atoms[1:]) + "\nEND\n")
    with pytest.raises(ValueError, match="non-standard residue"):
        structure_template_from_pdb(modified)

    # two chains: the one to use has to be named
    second_chain = [line[:21] + "B" + line[22:] for line in atoms]
    two_chains = tmp_path / "two_chains.pdb"
    two_chains.write_text("\n".join(atoms + ["TER"] + second_chain) + "\nEND\n")
    with pytest.raises(ValueError, match="say which one"):
        structure_template_from_pdb(two_chains)
    assert structure_template_from_pdb(two_chains, chain="B").sequence == GB1_SEQUENCE


def test_bonded_distance_limit_separates_bonded_from_missing_residues():
    # every bond of GB1 is under the limit and every i, i+2 distance is over it
    reference = structure_template_from_pdb(GB1_PDB).rigid_groups[0].reference_distances()
    assert np.diagonal(reference, 1).max() < MAX_BONDED_CA_DISTANCE < np.diagonal(reference, 2).min()


def test_structure_template_checks_its_groups_against_the_sequence():
    group = RigidGroup(np.arange(2, 8), helix_coordinates(6))
    template = StructureTemplate("GSGSGSGSGS", (group,))
    assert template.disordered_regions() == [(0, 2), (8, 10)]
    assert template.residue_numbers == ()

    with pytest.raises(ValueError, match="past the end"):
        StructureTemplate("GSGSGS", (group,))
    with pytest.raises(ValueError, match="at least one rigid group"):
        StructureTemplate("GSGSGSGSGS", ())
    with pytest.raises(ValueError, match="canonical"):
        StructureTemplate("GSGSGSGSGX", (group,))
    with pytest.raises(ValueError, match="one entry per residue"):
        StructureTemplate("GSGSGSGSGS", (group,), residue_numbers=(1, 2, 3))


# ---------------------------------------------------------------------------
# Rigid groups
# ---------------------------------------------------------------------------


def test_rigid_group_checks_its_indices_and_coordinates():
    group = RigidGroup([3, 4, 5, 9], helix_coordinates(4))
    assert len(group) == 4
    assert group.indices.dtype == np.int64 and group.coordinates.dtype == np.float64
    assert group.reference_distances().shape == (4, 4)
    with pytest.raises(ValueError):
        group.coordinates[0, 0] = 1.0  # stored read-only

    with pytest.raises(ValueError, match=f"at least {MIN_RIGID_GROUP_RESIDUES}"):
        RigidGroup([0, 1, 2], helix_coordinates(3))
    with pytest.raises(ValueError, match="strictly increasing"):
        RigidGroup([0, 2, 1, 3], helix_coordinates(4))
    with pytest.raises(ValueError, match="strictly increasing"):
        RigidGroup([-1, 0, 1, 2], helix_coordinates(4))
    with pytest.raises(ValueError, match="shape"):
        RigidGroup([0, 1, 2, 3], helix_coordinates(5))
    with pytest.raises(ValueError, match="integers"):
        RigidGroup([0.0, 1.0, 2.0, 3.0], helix_coordinates(4))
    with pytest.raises(ValueError, match="non-finite"):
        RigidGroup([0, 1, 2, 3], np.full((4, 3), np.nan))


def test_validate_rigid_groups_orders_groups_and_rejects_shared_residues():
    late = RigidGroup(np.arange(10, 16), helix_coordinates(6))
    early = RigidGroup(np.arange(2, 8), helix_coordinates(6))
    assert validate_rigid_groups([late, early], 20) == [early, late]

    with pytest.raises(ValueError, match="more than one rigid group"):
        validate_rigid_groups([early, RigidGroup(np.arange(7, 12), helix_coordinates(5))], 20)
    with pytest.raises(ValueError, match="past the end"):
        validate_rigid_groups([late], 15)
    with pytest.raises(ValueError, match="RigidGroup objects"):
        validate_rigid_groups([(2, 8)], 20)


def test_disordered_region_labels_number_the_runs_between_groups():
    # a group split by a two-residue loop, then a second group
    split = RigidGroup([2, 3, 6, 7], helix_coordinates(4))
    second = RigidGroup(np.arange(10, 14), helix_coordinates(4))
    labels = disordered_region_labels([split, second], 16)
    np.testing.assert_array_equal(labels, [1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 0, 0, 0, 0, 4, 4])
    np.testing.assert_array_equal(disordered_region_labels([], 3), [1, 1, 1])


def test_impose_on_maps_changes_only_the_blocks_of_the_groups():
    template = gb1_template()
    (group,) = template.rigid_groups
    maps = distance_maps(random_chain(3, len(template.sequence), seed=1))
    imposed = impose_on_maps(maps, [group])

    rows, columns = np.ix_(group.indices, group.indices)
    np.testing.assert_allclose(imposed[:, rows, columns], np.broadcast_to(group.reference_distances(), (3, 56, 56)))
    outside = np.ones(maps.shape[1:], dtype=bool)
    outside[rows, columns] = False
    np.testing.assert_array_equal(imposed[:, outside], maps[:, outside])
    assert not np.shares_memory(imposed, maps)


def test_build_rigid_groups_puts_the_structure_in_with_the_right_handedness():
    template = gb1_template()
    (group,) = template.rigid_groups
    rng = np.random.default_rng(2)

    # conformations that hold a slightly noisy copy of the domain; half of
    # them are mirrored, as conformations rebuilt from distances can be
    chains = chains_with_domain(template, n_frames=6, seed=3)
    chains[:, group.indices] += rng.normal(scale=0.3, size=(6, 56, 3))
    chains[::2, :, 0] *= -1.0
    assert left_handed_frames(chains, [group]).tolist() == [True, False] * 3

    built = build_rigid_groups(chains, [group])
    assert not left_handed_frames(built, [group]).any()
    np.testing.assert_allclose(group_rmsd(built, group), 0.0, atol=1e-9)

    # nothing but the group moves, apart from the mirroring: every distance
    # between disordered residues is as it was
    disordered = np.flatnonzero(disordered_region_labels([group], chains.shape[1]) > 0)
    np.testing.assert_allclose(distance_maps(built[:, disordered]), distance_maps(chains[:, disordered]), atol=1e-9)
    # the input is untouched, and a single conformation keeps its shape
    assert left_handed_frames(chains, [group])[0]
    assert build_rigid_groups(chains[1], [group]).shape == chains[1].shape

    with pytest.raises(ValueError, match="shape"):
        build_rigid_groups(np.zeros((2, 5)), [group])
    with pytest.raises(ValueError, match="non-finite"):
        build_rigid_groups(np.full_like(chains, np.nan), [group])


def test_move_out_of_rigid_groups_clears_overlapping_disordered_residues():
    template = gb1_template()
    (group,) = template.rigid_groups
    chains = chains_with_domain(template, n_frames=4, seed=5)
    disordered = np.flatnonzero(disordered_region_labels([group], chains.shape[1]) > 0)

    # put the middle of the N-terminal tail at the centre of the domain
    buried = len(N_TAIL) // 2
    chains[:, buried] = group.coordinates.mean(axis=0) + [0.3, 0.2, 0.1]

    def closest_approach(coordinates: np.ndarray) -> np.ndarray:
        difference = coordinates[:, disordered][:, :, None] - coordinates[:, group.indices][:, None]
        distances = np.linalg.norm(difference, axis=-1)
        separation = np.abs(disordered[:, None] - group.indices[None, :])
        return np.where(separation >= 3, distances, np.inf).min(axis=2)

    before = closest_approach(chains)
    assert (before < DEFAULT_CLEARANCE).any(axis=1).all()

    moved = move_out_of_rigid_groups(chains, [group])
    assert (closest_approach(moved) >= DEFAULT_CLEARANCE).all()

    # the domain and every residue that was already clear stay where they were
    np.testing.assert_array_equal(moved[:, group.indices], chains[:, group.indices])
    clear = before >= DEFAULT_CLEARANCE
    np.testing.assert_array_equal(moved[:, disordered][clear], chains[:, disordered][clear])

    # a residue bonded to a group sits inside the clearance of its neighbour
    # (3.81 A) and is left alone, as long as it is clear of the rest of the group
    straight = np.arange(6)[:, None] * np.array([BOND_LENGTH_A, 0.0, 0.0])
    rod = RigidGroup(np.arange(4), straight[:4])
    np.testing.assert_array_equal(move_out_of_rigid_groups(straight[None], [rod])[0], straight)

    with pytest.raises(ValueError, match="clearance"):
        move_out_of_rigid_groups(chains, [group], clearance=-1.0)


def test_build_helices_can_be_told_not_to_mirror():
    region = (4, 16)
    left_handed = helix_coordinates(20)
    left_handed[:, 0] *= -1.0
    chain = left_handed[None]
    assert left_handed_helices(chain, [region]).all()

    # by default the conformation is mirrored and the whole chain turns right-handed
    assert not left_handed_helices(build_helices(chain, [region]), [(0, 20)]).any()
    # without mirroring a right-handed helix is built onto the region and the rest stays left-handed
    kept = build_helices(chain, [region], mirror=False)
    assert not left_handed_helices(kept, [region]).any()
    assert left_handed_helices(kept[:, 16:], [(0, 4)]).all() or left_handed_helices(kept[:, :4], [(0, 4)]).all()


# ---------------------------------------------------------------------------
# Restraints
# ---------------------------------------------------------------------------


def test_group_restraint_forces_match_the_gradient_of_their_energy():
    # one contiguous group and one split by a loop
    contiguous = np.arange(2, 9)
    split = np.array([12, 13, 14, 19, 20, 21, 22])
    references = [distance_maps(random_chain(1, 7, seed=6))[0], distance_maps(random_chain(1, 7, seed=7))[0]]
    restraints = GroupRestraints([contiguous, split], references, 26, [400.0, 250.0])

    coordinates = torch.as_tensor(random_chain(2, 26, seed=8)).requires_grad_(True)
    (gradient,) = torch.autograd.grad(restraints.energy(coordinates).sum(), coordinates)
    forces = restraints.forces(coordinates.detach())
    torch.testing.assert_close(forces, -gradient, rtol=1e-8, atol=1e-8)

    # residues in no group feel nothing
    in_group = np.zeros(26, dtype=bool)
    in_group[np.concatenate([contiguous, split])] = True
    assert float(forces[:, ~in_group].abs().max()) == 0.0
    np.testing.assert_array_equal(restraints.excluded_pairs(), group_excluded_pairs([contiguous, split], 26))
    assert restraints.excluded_pairs()[12, 22] and not restraints.excluded_pairs()[8, 12]

    with pytest.raises(ValueError, match="another group"):
        GroupRestraints([contiguous, contiguous], references, 26, [1.0, 1.0])
    with pytest.raises(ValueError, match="reference distances of shape"):
        GroupRestraints([contiguous], [references[0][:5, :5]], 26, [1.0])
    with pytest.raises(ValueError, match="same length"):
        GroupRestraints([contiguous], references, 26, [1.0])
    with pytest.raises(ValueError, match=">= 0"):
        GroupRestraints([contiguous], references[:1], 26, [-1.0])


def test_group_restraints_vanish_at_the_reference_structure():
    template = gb1_template()
    (group,) = template.rigid_groups
    restraints = GroupRestraints([group.indices], [group.reference_distances()], len(template.sequence), [400.0])
    coordinates = torch.as_tensor(chains_with_domain(template, n_frames=1, seed=9))
    assert float(restraints.energy(coordinates)) == pytest.approx(0.0, abs=1e-9)
    assert float(restraints.forces(coordinates).abs().max()) < 1e-6


def test_pair_mask_limits_which_pairs_the_global_restraints_hold():
    n_residues = 30
    reference = distance_maps(random_chain(1, n_residues, seed=10))
    group = RigidGroup(np.arange(10, 20), helix_coordinates(10))
    labels = disordered_region_labels([group], n_residues)
    same_region = (labels[:, None] == labels[None, :]) & (labels[:, None] > 0)

    unmasked = DistanceRestraints(reference)
    masked = DistanceRestraints(reference, pair_mask=same_region)
    assert not unmasked.has_pair_mask and masked.has_pair_mask
    # only pairs within a tail, four or more apart: 2 * (6 + 5 + ... + 1)
    assert masked.n_restrained_pairs == 42
    # each tail residue has on average 4.2 partners, and the stiffness holding it is unchanged
    assert masked.pair_force_constant == pytest.approx(masked.force_constant / 4.2)

    # stretch everything by 20%: only pairs within a tail are pulled back
    distances = torch.as_tensor(1.2 * reference)
    dudr, _ = masked.pair_terms(distances, torch.zeros(1, dtype=torch.long))
    restrained = dudr[0] != 0
    assert bool(restrained.any())
    assert not bool(restrained[torch.as_tensor(~same_region)].any())

    with pytest.raises(ValueError, match="boolean array of shape"):
        DistanceRestraints(reference, pair_mask=np.ones((5, 5), dtype=bool))
    with pytest.raises(ValueError, match="symmetric"):
        DistanceRestraints(reference, pair_mask=np.triu(same_region | True, k=1))


def test_relaxation_holds_a_folded_domain_and_keeps_the_chain_joined_to_it():
    template = gb1_template()
    (group,) = template.rigid_groups
    sequence = template.sequence
    chains = move_out_of_rigid_groups(chains_with_domain(template, n_frames=4, seed=11), [group])
    settings = dict(device="cpu", progress_bar=False, seed=0)

    held = relax_conformations(chains, sequence, rigid_groups=[group], **settings)
    free = relax_conformations(chains, sequence, **settings)

    # held: about 0.25 A from the NMR structure; free: Mpipi-GG pushes the
    # domain's residues out to its own contact distances
    held_rmsd = group_rmsd(held.coordinates, group)
    free_rmsd = group_rmsd(free.coordinates, group)
    assert held_rmsd.max() < 0.5
    assert free_rmsd.min() > 3 * held_rmsd.max()
    assert not left_handed_frames(held.coordinates, [group]).any()

    # the chain stays connected, including where the tails join the domain
    bonds = np.linalg.norm(np.diff(held.coordinates, axis=1), axis=-1)
    assert np.abs(bonds - BOND_LENGTH_A).max() < 1.0
    assert np.isfinite(held.coordinates).all()

    # no disordered residue is left inside the domain
    disordered = np.flatnonzero(disordered_region_labels([group], len(sequence)) > 0)
    cross = np.linalg.norm(
        held.coordinates[:, disordered][:, :, None] - held.coordinates[:, group.indices][:, None], axis=-1
    )
    separation = np.abs(disordered[:, None] - group.indices[None, :])
    assert np.where(separation >= 3, cross, np.inf).min() > 3.5

    assert held.settings["n_rigid_groups"] == 1
    assert held.settings["rigid_group_residues"] == 56
    assert free.settings["n_rigid_groups"] == 0


def test_relaxation_refuses_a_residue_in_both_a_helix_and_a_rigid_group():
    template = gb1_template()
    (group,) = template.rigid_groups
    chains = chains_with_domain(template, n_frames=1, seed=12)
    start = len(N_TAIL)
    with pytest.raises(ValueError, match="both a helical region and a rigid group"):
        relax_conformations(
            chains,
            template.sequence,
            rigid_groups=[group],
            helical_regions=[(start - 4, start + 6)],
            device="cpu",
            progress_bar=False,
        )


# ---------------------------------------------------------------------------
# The constraint
# ---------------------------------------------------------------------------


def initialized_constraint(template: StructureTemplate, **kwargs) -> StructureConstraint:
    """A StructureConstraint set up with the stand-in decoder and a 30-step sampler."""
    constraint = StructureConstraint(template, verbose=False, **kwargs)
    constraint.initialize(IdentityDecoder(), 1.0, n_steps=30, sequence_length=len(template.sequence))
    return constraint


def padded_maps(maps: np.ndarray) -> torch.Tensor:
    """Distance maps padded to the size the VAE decodes, shape (batch, 1, 384, 384)."""
    padded = torch.zeros((len(maps), 1, DISTANCE_MAP_SIZE, DISTANCE_MAP_SIZE))
    padded[:, 0, : maps.shape[1], : maps.shape[2]] = torch.as_tensor(maps, dtype=torch.float32)
    return padded


def test_structure_constraint_loss_is_the_mean_squared_deviation_over_group_pairs():
    template = gb1_template()
    (group,) = template.rigid_groups
    constraint = initialized_constraint(template, force_constant=2.0)
    assert constraint.iterations == DEFAULT_STRUCTURE_ITERATIONS
    assert constraint.sequence == template.sequence

    chains = chains_with_domain(template, n_frames=2, seed=13)
    exact = padded_maps(distance_maps(chains))
    per_conformer, mean = constraint.compute_loss(exact)
    assert float(per_conformer.abs().max()) < 1e-6 and float(mean) < 1e-6

    # every distance in the domain's block 1.5 A too long: loss = k/2 * 1.5^2
    index = torch.tensor(group.indices)
    stretched = exact.clone()
    stretched[1, 0, index[:, None], index[None, :]] += 1.5
    per_conformer, _ = constraint.compute_loss(stretched)
    assert float(per_conformer[0]) < 1e-6
    assert float(per_conformer[1]) == pytest.approx(0.5 * 2.0 * 1.5**2, rel=1e-4)

    # distances outside the block do not count
    elsewhere = exact.clone()
    elsewhere[:, 0, :5, :5] += 10.0
    assert float(constraint.compute_loss(elsewhere)[0].abs().max()) < 1e-6


def test_structure_constraint_guidance_pulls_the_block_towards_the_structure():
    template = gb1_template()
    (group,) = template.rigid_groups
    constraint = initialized_constraint(template, schedule=None)
    rows, columns = np.ix_(group.indices, group.indices)

    latents = padded_maps(distance_maps(random_chain(2, len(template.sequence), seed=14)))
    loss_before, _ = constraint.compute_loss(latents)
    guided = constraint.guide(latents, latents, 1.0, timestep=10)
    loss_after, _ = constraint.compute_loss(guided)
    assert (loss_after < loss_before).all()

    # only the block is touched
    change = (guided - latents)[:, 0].abs().numpy()
    outside = np.ones(change.shape[1:], dtype=bool)
    outside[rows, columns] = False
    assert change[:, outside].max() == 0.0
    assert change[:, rows, columns].max() > 0.0


def test_structure_constraint_checks_its_template_and_sequence():
    template = gb1_template()
    with pytest.raises(TypeError, match="StructureTemplate"):
        StructureConstraint(str(GB1_PDB))

    constraint = StructureConstraint(template, verbose=False)
    assert constraint.required_sequence() == template.sequence
    assert constraint.rigid_groups() == list(template.rigid_groups)
    with pytest.raises(ValueError, match="constraint.sequence"):
        constraint.initialize(IdentityDecoder(), 1.0, n_steps=30, sequence_length=len(template.sequence) + 1)

    from_pdb = StructureConstraint.from_pdb(GB1_PDB, n_terminal=N_TAIL, c_terminal=C_TAIL, iterations=2)
    assert from_pdb.sequence == template.sequence and from_pdb.iterations == 2


def test_multi_constraint_passes_on_rigid_groups_and_the_required_sequence():
    template = gb1_template()
    structure = StructureConstraint(template, verbose=False)
    combined = MultiConstraint([structure, RgConstraint(25.0, verbose=False)], verbose=False)
    assert combined.rigid_groups() == list(template.rigid_groups)
    assert combined.required_sequence() == template.sequence
    assert combined.iterations == DEFAULT_STRUCTURE_ITERATIONS
    assert MultiConstraint([RgConstraint(25.0, verbose=False)], verbose=False).required_sequence() is None
    assert RgConstraint(25.0).rigid_groups() == [] and HelicityConstraint(2, 12).required_sequence() is None

    other = StructureConstraint(gb1_template(c_terminal=C_TAIL + "G"), verbose=False)
    with pytest.raises(ValueError, match="different sequences"):
        MultiConstraint([structure, other], verbose=False).required_sequence()

    # two constraints may not both hold the same residues
    twice = MultiConstraint([structure, StructureConstraint(template, verbose=False)], verbose=False)
    with pytest.raises(ValueError, match="more than one rigid group"):
        twice.initialize(IdentityDecoder(), 1.0, n_steps=30, sequence_length=len(template.sequence))

    # nor may a helix be asked for inside a folded domain; in a tail is fine
    domain_start = len(N_TAIL)
    inside = MultiConstraint([structure, HelicityConstraint(domain_start - 4, domain_start + 8)], verbose=False)
    with pytest.raises(ValueError, match="overlaps a folded domain"):
        inside.initialize(IdentityDecoder(), 1.0, n_steps=30, sequence_length=len(template.sequence))
    in_tail = MultiConstraint([structure, HelicityConstraint(2, domain_start - 2)], verbose=False)
    in_tail.initialize(IdentityDecoder(), 1.0, n_steps=30, sequence_length=len(template.sequence))


def test_generation_checks_the_sequence_and_imposes_groups_on_either_kind_of_map():
    template = gb1_template()
    (group,) = template.rigid_groups
    constraint = StructureConstraint(template, verbose=False)

    generation._check_constraint_sequence(constraint, template.sequence)
    generation._check_constraint_sequence(RgConstraint(25.0), "GSGSGS")
    generation._check_constraint_sequence(None, "GSGSGS")
    # same length, different residue: only the sequence check can catch this
    with pytest.raises(ValueError, match="different sequence"):
        generation._check_constraint_sequence(constraint, "A" + template.sequence[1:])

    assert generation._rigid_groups(constraint) == [group]
    assert generation._rigid_groups(None) == [] and generation._rigid_groups(object()) == []

    maps = distance_maps(random_chain(2, len(template.sequence), seed=15))
    rows, columns = np.ix_(group.indices, group.indices)
    from_numpy = generation._impose_rigid_groups(maps, [group])
    from_torch = generation._impose_rigid_groups(torch.as_tensor(maps, dtype=torch.float32), [group])
    assert isinstance(from_numpy, np.ndarray) and isinstance(from_torch, torch.Tensor)
    assert from_torch.dtype == torch.float32
    np.testing.assert_allclose(from_numpy[0, rows, columns], group.reference_distances())
    np.testing.assert_allclose(from_torch.numpy(), from_numpy, atol=1e-4)


# ---------------------------------------------------------------------------
# The real models
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_weights
def test_structure_constraint_gives_a_folded_domain_with_disordered_tails():
    from starling import generate

    constraint = StructureConstraint.from_pdb(GB1_PDB, n_terminal=N_TAIL, c_terminal=C_TAIL, verbose=False)
    (group,) = constraint.rigid_groups()
    settings = dict(
        conformations=8,
        seed=7,
        return_single_ensemble=True,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
    )

    def map_rmsd(ensemble) -> np.ndarray:
        upper = np.triu_indices(len(group), k=1)
        block = ensemble.distance_maps()[:, group.indices[:, None], group.indices[None, :]]
        return np.sqrt(((block[:, upper[0], upper[1]] - group.reference_distances()[upper]) ** 2).mean(axis=1))

    unconstrained = generate(constraint.sequence, **settings)
    constrained = generate(constraint.sequence, constraint=constraint, return_structures=True, **settings)

    # the maps hold the domain to a few Angstroms; without the constraint the
    # same residues are an expanded chain, tens of Angstroms away
    assert map_rmsd(unconstrained).mean() > 10.0
    assert map_rmsd(constrained).mean() < 4.0

    # the structures hold the real domain, the right way round, on an intact chain
    coordinates = constrained.trajectory.traj.xyz.astype(np.float64) * 10.0
    assert group_rmsd(coordinates, group).max() < 0.5
    assert not left_handed_frames(coordinates, [group]).any()
    bonds = np.linalg.norm(np.diff(coordinates, axis=1), axis=-1)
    assert np.abs(bonds - BOND_LENGTH_A).max() < 1.5

    # and the disordered tails are outside it
    disordered = np.flatnonzero(disordered_region_labels([group], len(constraint.sequence)) > 0)
    cross = np.linalg.norm(coordinates[:, disordered][:, :, None] - coordinates[:, group.indices][:, None], axis=-1)
    separation = np.abs(disordered[:, None] - group.indices[None, :])
    assert np.where(separation >= 3, cross, np.inf).min() > 3.5

    # a constraint cannot be used with a sequence it was not made for
    with pytest.raises(ValueError, match="different sequence"):
        generate("A" + constraint.sequence[1:], constraint=constraint, **settings)
