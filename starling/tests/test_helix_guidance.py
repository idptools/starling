"""
Tests for constraint guidance on the clean estimate and for helices in 3D.

Most of these use small synthetic chains and stand-in models, so they are
fast and never need model weights. They check that

* guidance evaluates its loss on the sampler's clean estimate, carries the
  correction into the noisy latents, and cannot overshoot a stiff constraint;
* HelicityConstraint weights pairs by inverse helical distance;
* build_helices() makes right-handed ideal helices and keeps the chain
  connected;
* relaxation with helical_regions keeps a helix that Mpipi-GG alone pulls
  apart.

The final test runs the real models and is marked slow / requires_weights.
"""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch

from starling.data.schedulers import cosine_beta_schedule
from starling.inference.constraints import (
    DEFAULT_HELICITY_GUIDANCE_START,
    DEFAULT_HELICITY_ITERATIONS,
    MAX_UPDATE_NORM,
    DistanceConstraint,
    HelicityConstraint,
    MultiConstraint,
    RgConstraint,
)
from starling.minimizer import MpipiGG, relax_conformations
from starling.minimizer.helix_restraints import HelixRestraints, helix_excluded_pairs
from starling.models.diffusion import DiffusionModel
from starling.models.vae import VAE
from starling.samplers import SAMPLERS
from starling.structure.helix import (
    MIN_HELIX_RESIDUES,
    build_helices,
    left_handed_frames,
    validate_helical_regions,
)
from starling.utilities import helix_coordinates, helix_dm

# number of training timesteps of the stand-in diffusion model
TRAINING_TIMESTEPS = 1000

# a mix of charged, aromatic, aliphatic and proline residues (as in test_minimizer.py)
SEQ = "MKDEYGSPLRRAEWFKDVHQNTSGICMKDEYGSPLRRAEW"
HELIX_REGION = (10, 26)

# Mpipi-GG bond length in Angstroms, used to build synthetic chains
BOND_LENGTH_A = 3.81

# helix_dm() returns float32 distances, so coordinates built in float64 match
# it to about 1e-6 A rather than to float64 precision
FLOAT32_DISTANCE_TOLERANCE_A = 1e-5


class IdentityDecoder:
    """VAE stand-in whose decoded distance maps are the latents themselves."""

    device = torch.device("cpu")

    @staticmethod
    def decode(latents):
        return latents


def stub_diffusion(model=None) -> DiffusionModel:
    """Return a minimal diffusion model with a real cosine noise schedule (as in test_samplers.py)."""
    betas = cosine_beta_schedule(TRAINING_TIMESTEPS)
    alpha = torch.cumprod(1 - betas, dim=0)
    alpha_prev = torch.cat([torch.ones(1), alpha[:-1]])
    if model is None:
        model = lambda x, t, c, mask: 0.1 * x + t[:, None, None, None] * 0.0001  # noqa: E731
    return cast(
        DiffusionModel,
        SimpleNamespace(
            device=torch.device("cpu"),
            num_timesteps=TRAINING_TIMESTEPS,
            alphas_cumprod=alpha,
            betas=betas,
            sqrt_recip_alphas=torch.sqrt(1 / (1 - betas)),
            sqrt_one_minus_alphas_cumprod=torch.sqrt(1 - alpha),
            posterior_variance=betas * (1 - alpha_prev) / (1 - alpha),
            latent_space_scaling_factor=1.0,
            sequence2labels=lambda tokens, mask, salt: tokens,
            model=model,
        ),
    )


def random_chain(n_frames: int, n_residues: int, seed: int) -> np.ndarray:
    """Build random-walk chains with Mpipi-GG bond lengths, in Angstroms."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n_frames, n_residues, 3))
    steps *= BOND_LENGTH_A / np.linalg.norm(steps, axis=-1, keepdims=True)
    return np.cumsum(steps, axis=1)


def distance_maps(coordinates: np.ndarray) -> np.ndarray:
    """Pairwise distance maps of coordinates with shape (n_frames, n, 3)."""
    return np.linalg.norm(coordinates[:, :, None] - coordinates[:, None], axis=-1)


def helix_distance_rmsd(coordinates: np.ndarray, region: tuple[int, int]) -> np.ndarray:
    """Per-frame RMSD (Angstroms) between a region's pair distances and an ideal helix's."""
    start, end = region
    upper = np.triu_indices(end - start, k=1)
    block = distance_maps(coordinates)[:, start:end, start:end]
    return np.sqrt(((block[:, upper[0], upper[1]] - helix_dm(end - start)[upper]) ** 2).mean(axis=1))


# ---------------------------------------------------------------------------
# Ideal helix geometry
# ---------------------------------------------------------------------------


def test_helix_coordinates_are_a_right_handed_alpha_helix():
    xyz = helix_coordinates(12)
    b1, b2, b3 = xyz[1] - xyz[0], xyz[2] - xyz[1], xyz[3] - xyz[2]

    # a right-handed helix has a positive virtual C-alpha dihedral, about +50
    # degrees for an alpha-helix
    normal_1, normal_2 = np.cross(b1, b2), np.cross(b2, b3)
    dihedral = np.degrees(np.arctan2(np.linalg.norm(b2) * (b1 @ np.cross(b2, b3)), normal_1 @ normal_2))
    assert dihedral == pytest.approx(50.0, abs=1.0)

    # C-alpha distances between residues i and i+1 ... i+4 of an alpha-helix
    np.testing.assert_allclose(helix_dm(12)[0, 1:5], [3.83, 5.43, 5.05, 6.20], atol=0.01)
    np.testing.assert_allclose(distance_maps(xyz[None])[0], helix_dm(12), atol=1e-5)


# ---------------------------------------------------------------------------
# Guidance on the clean estimate
# ---------------------------------------------------------------------------


def _distance_constraint(**kwargs) -> DistanceConstraint:
    """A constraint on one pair of a 4-residue map, decoded through the identity decoder."""
    constraint = DistanceConstraint(0, 1, target=0.0, verbose=False, schedule=None, **kwargs)
    return constraint.initialize(IdentityDecoder(), torch.tensor(1.0), TRAINING_TIMESTEPS, 4)


def test_guide_evaluates_the_loss_on_the_clean_estimate_and_scales_the_correction():
    constraint = _distance_constraint()
    noisy = torch.zeros(2, 1, 4, 4)
    clean = torch.zeros(2, 1, 4, 4)
    clean[:, 0, 0, 1] = 2.0
    clean[:, 0, 1, 0] = 2.0

    # the noisy latents already satisfy the constraint, so only the clean
    # estimate can be the source of any update
    full = constraint.guide(noisy, clean, 1.0, timestep=500) - noisy
    half = constraint.guide(noisy, clean, 0.5, timestep=500) - noisy
    assert full[:, 0, 0, 1].max() < 0
    torch.testing.assert_close(half, 0.5 * full)

    # apply() is guide() with the latents as their own clean estimate
    torch.testing.assert_close(constraint.apply(clean, timestep=500), constraint.guide(clean, clean, 1.0, 500))


@pytest.mark.parametrize("constraint_weight", [1.0, 1e3, 1e6])
def test_a_stiff_constraint_never_overshoots_its_target(constraint_weight):
    # Through the identity decoder the loss is exactly quadratic in the
    # latents. An uncapped gradient step with a large weight used to jump far
    # past the target, leaving the conformer further from it than it started.
    constraint = _distance_constraint(constraint_weight=constraint_weight, force_constant=50.0)
    latents = torch.zeros(1, 1, 4, 4)
    latents[:, 0, 0, 1] = 1.0
    latents[:, 0, 1, 0] = 1.0

    loss_before, _ = constraint.compute_loss(latents)
    guided = constraint.apply(latents, timestep=500)
    loss_after, _ = constraint.compute_loss(guided)

    assert loss_after <= loss_before
    # the pair moved towards its target of zero without going past it
    assert 0.0 <= guided[0, 0, 0, 1] <= latents[0, 0, 0, 1]
    assert (guided - latents).norm() <= MAX_UPDATE_NORM + 1e-5


def test_more_iterations_move_further_towards_the_target():
    latents = torch.zeros(1, 1, 4, 4)
    latents[:, 0, 0, 1] = 1.0
    latents[:, 0, 1, 0] = 1.0
    remaining = []
    for iterations in (1, 4):
        constraint = _distance_constraint(constraint_weight=1e6, iterations=iterations)
        remaining.append(float(constraint.apply(latents, timestep=500)[0, 0, 0, 1]))
    assert 0.0 <= remaining[1] < remaining[0]


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True, "2"])
def test_iterations_must_be_a_positive_integer(iterations):
    with pytest.raises(ValueError, match="iterations"):
        RgConstraint(target=20.0, iterations=iterations)


def test_multiconstraint_uses_the_iterations_of_its_active_constraints():
    helicity = HelicityConstraint(0, 8)
    radius = RgConstraint(target=20.0)
    combined = MultiConstraint([radius, helicity], verbose=False)
    combined.initialize(IdentityDecoder(), torch.tensor(1.0), TRAINING_TIMESTEPS, 10)

    assert helicity.iterations == DEFAULT_HELICITY_ITERATIONS
    assert helicity.guidance_start == DEFAULT_HELICITY_GUIDANCE_START
    assert combined.helical_regions() == [(0, 8)]
    assert radius.helical_regions() == []

    # timesteps count down: early in sampling only the Rg constraint is active
    early, late = int(0.9 * TRAINING_TIMESTEPS), int(0.1 * TRAINING_TIMESTEPS)
    assert combined._iterations_at(early, TRAINING_TIMESTEPS) == 1
    assert combined._iterations_at(late, TRAINING_TIMESTEPS) == DEFAULT_HELICITY_ITERATIONS


class RecordingGuide:
    """Constraint stand-in that records what a sampler hands to guide()."""

    def __init__(self):
        self.calls = []

    def initialize(self, encoder_model, latent_space_scaling_factor, n_steps, sequence_length):
        pass

    verbose = False

    def guide(self, latents, clean_estimate, signal_scale, timestep, logger=None):
        self.calls.append((latents.clone(), clean_estimate.clone(), float(signal_scale), timestep))
        return latents


def test_ddim_hands_constraints_the_clean_estimate_and_the_next_signal_scale():
    # a model that always predicts zero noise makes the clean estimate
    # latents / sqrt(alpha_bar) at the timestep each step starts from
    diffusion = stub_diffusion(model=lambda x, t, c, mask: torch.zeros_like(x))
    sampler = SAMPLERS["ddim"](diffusion, cast(VAE, IdentityDecoder()), 30)
    constraint = RecordingGuide()
    torch.manual_seed(0)
    sampler.sample(2, "AAAA", show_per_step_progress_bar=False, constraint=constraint)

    assert [call[3] for call in constraint.calls] == sampler.timesteps
    signal_scales = sampler.alphas_cumprod.sqrt()
    for step_index, (latents, clean_estimate, signal_scale, _) in enumerate(constraint.calls):
        is_last_step = step_index == sampler.n_steps - 1
        expected_scale = 1.0 if is_last_step else float(signal_scales[sampler.timesteps[step_index + 1]])
        assert signal_scale == pytest.approx(expected_scale)
        # with zero predicted noise a DDIM step lands on signal_scale * clean estimate
        landed_scale = float(signal_scales[sampler.next_timesteps[step_index]])
        torch.testing.assert_close(latents, landed_scale * clean_estimate, rtol=1e-4, atol=1e-5)


def test_ddpm_skips_guidance_where_the_clean_estimate_is_unusable():
    from starling.samplers.sampler_utilities import MINIMUM_SIGNAL_SCALE

    sampler = SAMPLERS["ddpm"](stub_diffusion(), cast(VAE, IdentityDecoder()), 30)
    constraint = RecordingGuide()
    torch.manual_seed(0)
    sampler.sample(1, "AAAA", show_per_step_progress_bar=False, constraint=constraint)

    usable = [t for t in sampler.timesteps if t != 0 and sampler.alphas_cumprod[t].sqrt() >= MINIMUM_SIGNAL_SCALE]
    assert 0 < len(usable) < sampler.n_steps - 1
    assert [call[3] for call in constraint.calls] == usable
    assert all(torch.isfinite(call[1]).all() for call in constraint.calls)


# ---------------------------------------------------------------------------
# HelicityConstraint loss
# ---------------------------------------------------------------------------


def _helicity_maps(scale: float = 1.0) -> torch.Tensor:
    """Uncropped (1, 1, 384, 384) maps holding an ideal helix scaled by ``scale``."""
    return torch.from_numpy(helix_dm(384) * scale)[None, None]


def test_helicity_loss_is_zero_for_a_helix_and_weights_pairs_by_inverse_distance():
    constraint = HelicityConstraint(5, 25, verbose=False)
    constraint.initialize(IdentityDecoder(), torch.tensor(1.0), TRAINING_TIMESTEPS, 40)

    loss, _ = constraint.compute_loss(_helicity_maps())
    assert float(loss) == pytest.approx(0.0, abs=1e-8)

    # stretch one short and one long pair by the same amount: the short pair
    # (i, i+3 at 5.05 A) must cost more than the long one (i, i+19 at 28.7 A)
    short_pair, long_pair = _helicity_maps(), _helicity_maps()
    short_pair[0, 0, 5, 8] += 2.0
    long_pair[0, 0, 5, 24] += 2.0
    short_loss, _ = constraint.compute_loss(short_pair)
    long_loss, _ = constraint.compute_loss(long_pair)
    reference = helix_dm(20)
    expected_ratio = (reference[0, 19] + 1e-2) / (reference[0, 3] + 1e-2)
    assert float(short_loss / long_loss) == pytest.approx(float(expected_ratio), rel=1e-4)

    # pairs outside the region do not count
    outside = _helicity_maps()
    outside[0, 0, 0, 30] += 10.0
    assert float(constraint.compute_loss(outside)[0]) == pytest.approx(0.0, abs=1e-8)


# ---------------------------------------------------------------------------
# Building helices in 3D
# ---------------------------------------------------------------------------


def test_helical_regions_are_validated_sorted_and_merged():
    assert validate_helical_regions([(20, 30), (2, 8), (6, 12)], 40) == [(2, 12), (20, 30)]
    # regions that only touch stay separate helices
    assert validate_helical_regions([(2, 8), (8, 14)], 40) == [(2, 8), (8, 14)]
    for bad_region in [(-1, 5), (5, 41), (7, 7), (9, 3), (1.0, 5), (1, 5, 9)]:
        with pytest.raises(ValueError, match="helical region"):
            validate_helical_regions([bad_region], 40)


def test_build_helices_makes_right_handed_ideal_helices_and_keeps_the_chain_connected():
    chains = random_chain(n_frames=6, n_residues=len(SEQ), seed=1)
    # give half the frames a left-handed helix in the region, so mirroring is exercised
    start, end = HELIX_REGION
    left_handed = helix_coordinates(end - start) * np.array([-1.0, 1.0, 1.0])
    chains[:3, start:end] = left_handed + chains[:3, start : start + 1]
    assert left_handed_frames(chains, [HELIX_REGION])[:3].all()

    original = chains.copy()
    built = build_helices(chains, [HELIX_REGION])
    np.testing.assert_array_equal(chains, original)  # the input is not modified

    np.testing.assert_allclose(helix_distance_rmsd(built, HELIX_REGION), 0.0, atol=FLOAT32_DISTANCE_TOLERANCE_A)
    assert not left_handed_frames(built, [HELIX_REGION]).any()

    # every bond outside the helix, including the two into and out of it, is unchanged
    bonds_before = np.linalg.norm(np.diff(original, axis=1), axis=-1)
    bonds_after = np.linalg.norm(np.diff(built, axis=1), axis=-1)
    outside_helix = np.ones(len(SEQ) - 1, dtype=bool)
    outside_helix[start : end - 1] = False
    np.testing.assert_allclose(bonds_after[:, outside_helix], bonds_before[:, outside_helix], atol=1e-8)

    # the flanks moved as rigid bodies, so their internal distances are unchanged
    np.testing.assert_allclose(
        distance_maps(built)[:, :start, :start], distance_maps(original)[:, :start, :start], atol=1e-8
    )
    np.testing.assert_allclose(distance_maps(built)[:, end:, end:], distance_maps(original)[:, end:, end:], atol=1e-8)


def test_build_helices_handles_single_frames_several_regions_and_short_regions():
    chain = random_chain(n_frames=1, n_residues=len(SEQ), seed=2)[0]
    regions = [(2, 10), (20, 34)]
    built = build_helices(chain, regions)
    assert built.shape == chain.shape
    for region in regions:
        np.testing.assert_allclose(helix_distance_rmsd(built[None], region), 0.0, atol=FLOAT32_DISTANCE_TOLERANCE_A)
    assert not left_handed_frames(built[None], regions).any()

    with pytest.warns(UserWarning, match="not built as a helix"):
        unchanged = build_helices(chain, [(5, 5 + MIN_HELIX_RESIDUES - 1)])
    np.testing.assert_array_equal(unchanged, chain)

    with pytest.raises(ValueError, match="helical region"):
        build_helices(chain, [(30, len(SEQ) + 1)])


# ---------------------------------------------------------------------------
# Holding helices during relaxation
# ---------------------------------------------------------------------------


def test_helix_restraint_forces_match_the_gradient_of_their_energy():
    torch.manual_seed(3)
    restraints = HelixRestraints([(2, 10), (14, 22)], 26)
    coordinates = torch.as_tensor(random_chain(2, 26, seed=4)).requires_grad_(True)
    energy = restraints.energy(coordinates)
    (gradient,) = torch.autograd.grad(energy.sum(), coordinates)
    torch.testing.assert_close(restraints.forces(coordinates.detach()), -gradient, rtol=1e-8, atol=1e-8)

    # an ideal helix has no restraint energy and feels no restraint force
    ideal = torch.as_tensor(helix_coordinates(26))[None]
    whole_chain = HelixRestraints([(0, 26)], 26)
    assert float(whole_chain.energy(ideal)) == pytest.approx(0.0, abs=1e-6)
    assert float(whole_chain.forces(ideal).abs().max()) < 1e-3


def test_excluded_pairs_feel_no_nonbonded_forces():
    excluded = helix_excluded_pairs([HELIX_REGION], len(SEQ))
    plain = MpipiGG(SEQ, device="cpu", dtype=torch.float64)
    with_exclusions = MpipiGG(SEQ, device="cpu", dtype=torch.float64, excluded_pairs=excluded)

    # a chain that is an ideal helix throughout: its i, i+3 pairs sit well
    # inside the Wang-Frenkel wall, so Mpipi-GG pushes them apart
    coordinates = torch.as_tensor(helix_coordinates(len(SEQ)))[None]
    start, end = HELIX_REGION
    interior = slice(start + 4, end - 4)
    plain_forces = plain.evaluate(coordinates).forces
    excluded_forces = with_exclusions.evaluate(coordinates).forces
    assert plain_forces[0, interior].abs().max() > 1.0
    assert not torch.allclose(plain_forces[0, interior], excluded_forces[0, interior])

    # both the mask and the well depth are switched off for excluded pairs
    # (the fused CUDA kernel reads the well depth, not the mask)
    assert not with_exclusions._wf_mask[torch.as_tensor(excluded)].any()
    assert float(with_exclusions._eps_alpha[torch.as_tensor(excluded)].abs().max()) == 0.0
    assert float(with_exclusions._qq[torch.as_tensor(excluded)].abs().max()) == 0.0

    with pytest.raises(ValueError, match="excluded_pairs"):
        MpipiGG(SEQ, device="cpu", excluded_pairs=np.zeros((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="symmetric"):
        MpipiGG(SEQ, device="cpu", excluded_pairs=np.triu(excluded, k=1))


def test_relaxation_keeps_a_built_helix_that_mpipi_gg_alone_pulls_apart():
    chains = build_helices(random_chain(n_frames=4, n_residues=len(SEQ), seed=5), [HELIX_REGION])
    settings = dict(device="cpu", progress_bar=False, seed=0)

    held = relax_conformations(chains, SEQ, helical_regions=[HELIX_REGION], **settings)
    free = relax_conformations(chains, SEQ, **settings)

    # held: 0.16-0.22 A from an ideal helix; free: 0.9-1.1 A, even though the
    # default restraints hold its i, i+4 and longer distances at their starting
    # (helical) values
    held_rmsd = helix_distance_rmsd(held.coordinates, HELIX_REGION)
    free_rmsd = helix_distance_rmsd(free.coordinates, HELIX_REGION)
    assert held_rmsd.max() < 0.4
    assert free_rmsd.min() > 2 * held_rmsd.max()

    assert not left_handed_frames(held.coordinates, [HELIX_REGION]).any()
    assert held.settings["helical_regions"] == [list(HELIX_REGION)]

    # i, i+3 stays close to the 5.05 A of a helix instead of being pushed out
    # to the Wang-Frenkel wall
    start, end = HELIX_REGION
    held_maps = distance_maps(held.coordinates)[:, start:end, start:end]
    free_maps = distance_maps(free.coordinates)[:, start:end, start:end]
    assert np.diagonal(held_maps, 3, 1, 2).mean() == pytest.approx(5.05, abs=0.3)
    assert np.diagonal(free_maps, 3, 1, 2).mean() > 6.0

    # the chain stays connected, including across the ends of the helix
    bonds = np.linalg.norm(np.diff(held.coordinates, axis=1), axis=-1)
    assert np.abs(bonds - BOND_LENGTH_A).max() < 1.0
    assert np.isfinite(held.coordinates).all()


# ---------------------------------------------------------------------------
# The real models
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.requires_weights
def test_helicity_constraint_gives_helix_sized_maps_and_helical_structures():
    from starling import generate

    sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"
    region = (30, 50)
    settings = dict(
        conformations=16,
        seed=7,
        return_single_ensemble=True,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
    )

    def map_rmsd(ensemble) -> np.ndarray:
        start, end = region
        upper = np.triu_indices(end - start, k=1)
        block = ensemble.distance_maps()[:, start:end, start:end]
        return np.sqrt(((block[:, upper[0], upper[1]] - helix_dm(end - start)[upper]) ** 2).mean(axis=1))

    unconstrained = generate(sequence, **settings)
    constrained = generate(
        sequence,
        constraint=HelicityConstraint(*region, verbose=False),
        return_structures=True,
        **settings,
    )

    # the maps reach about as close to a helix as the VAE can express (a true
    # helix passed through it is 1.2 A from itself); unconstrained maps are
    # several Angstroms away
    assert map_rmsd(unconstrained).mean() > 3.5
    assert map_rmsd(constrained).mean() < 1.8

    # a stronger weight must not make things worse, as it did before the
    # guidance step was capped
    stronger = generate(
        sequence, constraint=HelicityConstraint(*region, verbose=False, constraint_weight=10.0), **settings
    )
    assert map_rmsd(stronger).mean() < 2.0

    # the structures have real, right-handed helices and an intact chain
    coordinates = constrained.trajectory.traj.xyz.astype(np.float64) * 10.0
    assert helix_distance_rmsd(coordinates, region).max() < 0.6
    assert not left_handed_frames(coordinates, [region]).any()
    bonds = np.linalg.norm(np.diff(coordinates, axis=1), axis=-1)
    assert np.abs(bonds - BOND_LENGTH_A).max() < 1.5
