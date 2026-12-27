from __future__ import annotations

import math
import os
import warnings
from abc import ABC
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Tuple

import torch
from einops import rearrange, reduce
from tqdm.auto import tqdm

from starling import configs
from starling.structure.rigid_groups import RigidGroup, validate_rigid_groups
from starling.structure.template import StructureTemplate, structure_template_from_pdb
from starling.utilities import deterministic_cudnn, helix_dm
from starling.utilities import symmetrize_tensor_distance_maps as symmetrize_distance_maps

if TYPE_CHECKING:
    from starling.models.vae import VAE

# Batch size the existing constraint_weight values were tuned at (the default
# generate() batch size, configs.DEFAULT_BATCH_SIZE, at the time). Guidance used
# to differentiate the batch-mean loss, so each conformer's update scaled as
# 1 / batch_size. Each conformer now gets the gradient of its own loss divided by
# this constant, which leaves guidance at this batch size unchanged and makes it
# independent of batch size.
REFERENCE_BATCH_SIZE = 100

# Accepted values for a constraint's time-dependent guidance schedule; None
# keeps a constant weight of 1.0 throughout sampling
VALID_SCHEDULES = ("cosine", "bell_shaped", "linear", None)

# A conformer whose loss is above the batch-mean loss is pushed harder, by
# their ratio, up to this factor. Below MIN_MEAN_LOSS_FOR_SCALING the batch
# mean is too close to zero to divide by, and every conformer is pushed alike.
MAX_LOSS_SCALE = 2.0
MIN_MEAN_LOSS_FOR_SCALING = 1e-6

# Largest change one guidance iteration can make to a conformer's latents (L2
# norm over its 576 latent values, which are of order one each)
MAX_UPDATE_NORM = 1.0
UPDATE_NORM_EPSILON = 1e-6

# A guidance iteration never moves further down the gradient than this
# multiple of the Polyak step, loss / |gradient|^2 (Polyak, B. T. (1987),
# Introduction to Optimization; Hazan & Kakade (2019), arXiv:1905.00313). For
# the harmonic losses used here the Polyak step goes half-way to where a
# linear extrapolation of the constraint's deviation reaches zero, so a step
# capped at it cannot overshoot the target, however large constraint_weight
# or force_constant are. Without the cap, stiff constraints overshot: through
# the VAE decoder a HelicityConstraint ended up further from a helix at
# constraint_weight=10 than at 1.
MAX_POLYAK_STEP_FRACTION = 1.0

# Gradient iterations HelicityConstraint runs per guided step. A helix is far
# from anything the diffusion model was trained on, so the model takes most
# of a correction back out again at the next step; several iterations per
# step are needed to get a region as close to a helix as the VAE can express.
# On an 85-residue sequence with a 20-residue helix, the region's distance
# RMSD to an ideal helix was 1.9 A with 1 iteration and 1.3 A with 4, against
# 1.2 A for a true helix passed through the VAE.
DEFAULT_HELICITY_ITERATIONS = 4

# Fraction of the way through sampling at which HelicityConstraint starts
# guiding. A helix is local structure, which the model only settles in the
# second half of sampling: starting half-way gave the same helices as guiding
# from the start (1.25 against 1.29 A in the test above) for half the cost.
DEFAULT_HELICITY_GUIDANCE_START = 0.5

# Side length of the (padded) distance maps the VAE decodes
DISTANCE_MAP_SIZE = 384

# Gradient iterations StructureConstraint runs per guided step (see
# DEFAULT_HELICITY_ITERATIONS for why more than one is needed). With ubiquitin
# (76 residues, PDB 1UBQ) between two disordered tails, its block of the
# distance maps was 4.2 A (RMSD) from the crystal structure's distances with
# 1 iteration and 2.9 A with 4, against 1.5 A for the real domain passed
# through the VAE and 25.7 A without guidance.
DEFAULT_STRUCTURE_ITERATIONS = 4


class Constraint(ABC):
    """
    Base class for constraints that guide sampling towards a target.

    At each guided diffusion step the sampler's estimate of the clean
    latents (what the current, still noisy, latents would denoise to) is
    decoded into distance maps, the constraint's loss is evaluated for every
    conformer, and the estimate is nudged down the gradient of that loss.
    The nudge is carried into the latents the step produced (see
    :meth:`guide`). The loss used to be evaluated on the decoded noisy
    latents themselves, which are not distance maps of anything until the
    last few steps: early in sampling a 20-residue region decoded to maps
    60 A (RMSD) from the ones the model was heading for.

    Each conformer is moved by the gradient of its own loss, divided by
    ``REFERENCE_BATCH_SIZE`` (100), so the guidance a conformer receives does
    not depend on how many conformers are sampled alongside it. Before this
    the gradient of the batch-mean loss was used, which made guidance scale
    as 1 / batch_size; dividing by ``REFERENCE_BATCH_SIZE`` keeps existing
    ``constraint_weight`` values (tuned at the default batch size of 100)
    meaning what they did at that batch size. A step is never longer than
    the Polyak step (see ``MAX_POLYAK_STEP_FRACTION``), so raising
    ``constraint_weight`` or ``force_constant`` tightens a constraint
    without overshooting its target.
    """

    def __init__(
        self,
        constraint_weight=1.0,
        schedule="cosine",
        verbose=True,
        guidance_start=0.0,
        guidance_end=1.0,
        iterations=1,
        fraction_of_conformers=1.0,
    ):
        """Initialize base constraint with common parameters.

        Parameters
        ----------
        constraint_weight : float, default=1.0
            Weight factor for the constraint. Guidance does not depend on
            batch size (see the class docstring).
        schedule : {"cosine", "bell_shaped", "linear"} or None, default="cosine"
            Scheduling function for time-dependent guidance strength.
            ``"cosine"`` fades guidance in smoothly from zero at the start of
            sampling to full strength at the end; ``"bell_shaped"`` peaks
            about 43% of the way through sampling; ``"linear"`` ramps
            linearly from zero at the start to full strength at the end; and
            None keeps a constant weight of 1.0 throughout.
        verbose : bool, default=True
            Whether to print debug information
        guidance_start : float, default=0.0
            Normalized timestep to start applying guidance (0.0 = beginning)
        guidance_end : float, default=1.0
            Normalized timestep to stop applying guidance (1.0 = end)
        iterations : int, default=1
            Number of gradient iterations per guided step. Each one decodes
            the corrected clean estimate again and moves it further down the
            gradient, so the cost of guidance grows in proportion. More
            iterations hold a constraint the model resists more tightly.
        fraction_of_conformers : float, default=1.0
            Fraction of the conformers of an ensemble the constraint is
            applied to, from 0.0 (none) to 1.0 (all of them). ``generate()``
            applies the constraint to the first
            ``fraction_of_conformers * conformations`` conformers of the
            ensemble (rounded to a whole number, see
            :meth:`n_constrained_conformers`) and generates the rest
            without it; see :func:`split_conformers_by_constraint`. A
            sampler called directly guides every conformer it is given.

        Raises
        ------
        ValueError
            If ``schedule`` is not one of the accepted values,
            ``iterations`` is not a positive integer, or
            ``fraction_of_conformers`` is not a number from 0 to 1.
        """
        if schedule not in VALID_SCHEDULES:
            raise ValueError(f"schedule must be one of {VALID_SCHEDULES}; got {schedule!r}")
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError(f"iterations must be a positive integer; got {iterations!r}")
        if (
            isinstance(fraction_of_conformers, bool)
            or not isinstance(fraction_of_conformers, Real)
            or not 0.0 <= fraction_of_conformers <= 1.0
        ):
            raise ValueError(f"fraction_of_conformers must be a number from 0 to 1; got {fraction_of_conformers!r}")

        # These will be set by the sampler
        self.encoder_model: VAE | None = None
        self.latent_space_scaling_factor: torch.Tensor | None = None
        self.n_steps: int | None = None
        self.device: torch.device | None = None

        # User-controlled parameters
        self.constraint_weight = constraint_weight
        self.schedule = schedule
        self.verbose = verbose

        self.guidance_start = guidance_start
        self.guidance_end = guidance_end
        self.iterations = int(iterations)
        self.fraction_of_conformers = float(fraction_of_conformers)

    def n_constrained_conformers(self, n_conformers: int) -> int:
        """
        How many conformers of an ensemble this constraint is applied to.

        Parameters
        ----------
        n_conformers : int
            Number of conformers in the ensemble.

        Returns
        -------
        int
            ``fraction_of_conformers * n_conformers`` rounded to the nearest
            whole number (a half rounds up), so between 0 and n_conformers.
        """
        return math.floor(self.fraction_of_conformers * n_conformers + 0.5)

    def helical_regions(self) -> list[tuple[int, int]]:
        """
        Regions this constraint asks to be built as helices in 3D structures.

        Returns
        -------
        list of (int, int)
            Each region as (start, end) residue indices, 0-based with end
            exclusive. Empty for every constraint except HelicityConstraint
            (and a MultiConstraint that holds one).
        """
        return []

    def rigid_groups(self) -> list[RigidGroup]:
        """
        Folded regions this constraint asks to be put into 3D structures.

        Returns
        -------
        list of RigidGroup
            Groups of residues with known coordinates (see
            starling.structure.rigid_groups). Empty for every constraint
            except StructureConstraint (and a MultiConstraint that holds one).
        """
        return []

    def required_sequence(self) -> str | None:
        """
        The sequence this constraint can only be used with, if there is one.

        Returns
        -------
        str or None
            None for every constraint except StructureConstraint (and a
            MultiConstraint that holds one), whose rigid groups belong to
            particular residues of a particular sequence.
        """
        return None

    def _setup_constraint(self):
        """Set up constraint-specific resources."""
        pass  # Implemented by subclasses

    def initialize(
        self,
        encoder_model: VAE,
        latent_space_scaling_factor: torch.Tensor,
        n_steps: int,
        sequence_length: int,
    ) -> "Constraint":
        """Called by the sampler to set model parameters."""
        self.encoder_model = encoder_model
        self.latent_space_scaling_factor = latent_space_scaling_factor
        self.n_steps = n_steps
        self.device = encoder_model.device
        self.sequence_length = sequence_length
        self._setup_constraint()
        return self

    def _require_n_steps(self) -> int:
        if self.n_steps is None:
            raise RuntimeError("Constraint must be initialized by a sampler first")
        return self.n_steps

    def should_apply_guidance(self, timestep: int, total_steps: int) -> bool:
        """
        Check if guidance should be applied at the current timestep.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.
        total_steps : int
            Total number of diffusion steps.

        Returns
        -------
        bool
            True if current timestep is within the guidance window.
        """
        t_frac = timestep / total_steps
        reverse = 1 - t_frac
        return self.guidance_start <= reverse <= self.guidance_end

    def cosine_weight(self, t, total_steps):
        """
        Cosine schedule for time-dependent guidance strength.

        The weight is cos^2(pi t / (2 T)), which is 0 at the start of sampling
        (t = T) and rises smoothly to 1 at the end (t = 0).

        Parameters
        ----------
        t : int
            Current timestep.
        total_steps : int
            Total number of steps.

        Returns
        -------
        float
            Guidance weight following cosine schedule.
        """
        t_scaled = t / total_steps
        return math.cos(t_scaled * math.pi / 2) ** 2

    def bell_shaped_schedule(self, timestep: int) -> float:
        """Bell-shaped schedule for time-dependent guidance strength.

        Creates a schedule that gradually increases guidance strength,
        peaks at timestep t/T ~ 0.57 (about 43% of the way through sampling,
        which runs from t = T down to 0), and then decreases again.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep

        Returns
        -------
        float
            Guidance strength factor (peaks a little before the middle of
            sampling)
        """
        normalized_t = timestep / self._require_n_steps()
        # The Gaussian factor is centred on t/T = 0.6, but multiplying by the
        # sine pulls the peak to t/T ~ 0.57, i.e. ~43% of the way through sampling
        return math.sin(normalized_t * math.pi) * math.exp(-((normalized_t - 0.6) ** 2) / 0.1)

    def get_adaptive_clip_threshold(self, timestep):
        """
        Get an adaptive clipping threshold that follows a cosine schedule.

        The threshold starts high at the beginning of sampling and gradually
        decreases, allowing larger gradients early on and more refined
        adjustments later.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.

        Returns
        -------
        float
            Clipping threshold for gradient magnitudes.
        """
        max_threshold = 2.0  # Maximum threshold at beginning
        min_threshold = 1.0  # Minimum threshold at end

        # Cosine decay from max_threshold to min_threshold
        fraction_complete = 1 - (timestep / self._require_n_steps())
        cosine_factor = math.cos(fraction_complete * math.pi / 2)
        return min_threshold + cosine_factor**2 * (max_threshold - min_threshold)

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the loss for this constraint without applying gradients.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Pre-computed distance maps from the latents

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            (per_batch_loss, total_loss) - Individual sample losses and mean loss
        """
        raise NotImplementedError("Subclasses should implement compute_loss")

    def _loss_for_guidance(
        self, distance_maps: torch.Tensor, timestep: int, total_steps: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.compute_loss(distance_maps)

    def apply(self, latents: torch.Tensor, timestep: int, logger=None) -> torch.Tensor:
        """
        Apply the constraint to latents that are themselves (close to) clean.

        This evaluates the loss on the decoded ``latents`` and moves them
        down its gradient; it is :meth:`guide` with the latents as their own
        clean estimate. Samplers call :meth:`guide` instead, because the
        latents they hold during sampling are noisy.

        Parameters
        ----------
        latents : torch.Tensor
            Latents in the diffusion model's scaled space, shape
            (batch, 1, 24, 24).
        timestep : int
            Current diffusion timestep, which sets the guidance window and
            the time-dependent weight.
        logger : ConstraintLogger or None, optional
            Logger to report this step's loss and update to. Default None.

        Returns
        -------
        torch.Tensor
            The guided latents, same shape as latents.
        """
        return self.guide(latents, latents, 1.0, timestep, logger=logger)

    def guide(
        self,
        latents: torch.Tensor,
        clean_estimate: torch.Tensor,
        signal_scale: torch.Tensor | float,
        timestep: int,
        logger=None,
    ) -> torch.Tensor:
        """
        Guide the latents a denoising step produced towards the constraint.

        The loss is evaluated on the decoded clean estimate, which is
        corrected by ``self.iterations`` gradient iterations (see
        :meth:`_guidance_update`). A noisy latent is
        signal_scale * (clean latent) + noise, so a correction c to the clean
        estimate is carried into the latents as signal_scale * c, leaving the
        noise as the sampler had it. This is how diffusion posterior sampling
        carries its correction (Chung et al. (2023), ICLR, arXiv:2209.14687,
        Algorithm 1), except that the gradient is taken with respect to the
        clean estimate rather than back through the diffusion model.

        Parameters
        ----------
        latents : torch.Tensor
            Latents the step produced, in the diffusion model's scaled space,
            shape (batch, 1, 24, 24).
        clean_estimate : torch.Tensor
            The sampler's estimate of the clean latents, same shape and space.
        signal_scale : torch.Tensor or float
            sqrt(alpha_bar) of the noise level ``latents`` are at: how much of
            a clean latent they contain (1.0 for fully denoised latents).
        timestep : int
            Timestep the denoising step started from, which sets the guidance
            window and the time-dependent weight.
        logger : ConstraintLogger or None, optional
            Logger to report this step's loss and update to. Default None.

        Returns
        -------
        torch.Tensor
            The guided latents, same shape as latents. They are returned
            unchanged outside the constraint's guidance window.

        Raises
        ------
        RuntimeError
            If the constraint has not been initialized by a sampler.
        """
        n_steps = self._require_n_steps()
        if self.encoder_model is None or self.latent_space_scaling_factor is None:
            raise RuntimeError("Constraint must be initialized by a sampler first")

        # Check if the constraint should be applied
        if not self.should_apply_guidance(timestep, n_steps):
            return latents

        with torch.inference_mode(False):
            # Get time-dependent scaling
            time_scale = self.get_time_scale(timestep)

            correction = torch.zeros_like(clean_estimate)
            for _ in range(self._iterations_at(timestep, n_steps)):
                per_batch_loss, base_grad = self._per_conformer_loss_and_gradient(
                    clean_estimate + correction, timestep, n_steps
                )
                update, loss_scale = self._guidance_update(per_batch_loss, base_grad, time_scale)
                correction = correction + update

            # Log if logger is provided
            if logger is not None and self.verbose:
                logger.update(
                    timestep,
                    self.__class__.__name__,
                    {
                        # loss before the last iteration's update, and the size
                        # of the whole step's correction to the clean estimate
                        "loss": per_batch_loss.mean().item(),
                        "grad_norm": correction.norm().item(),
                        "time_scale": time_scale,
                        "min_loss_scale": loss_scale.min().item(),
                        "max_loss_scale": loss_scale.max().item(),
                    },
                )

            return latents + signal_scale * correction.detach()

    def _iterations_at(self, timestep: int, total_steps: int) -> int:
        """
        Number of gradient iterations to run at a guided step.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.
        total_steps : int
            Total number of diffusion steps.

        Returns
        -------
        int
            ``self.iterations``; MultiConstraint overrides this.
        """
        return self.iterations

    def _guidance_update(
        self, per_batch_loss: torch.Tensor, base_grad: torch.Tensor, time_scale: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Turn every conformer's loss and gradient into one guidance iteration's update.

        Each conformer moves down its gradient by
        constraint_weight * time_scale * loss_scale, where loss_scale pushes
        conformers with an above-average loss harder (up to
        ``MAX_LOSS_SCALE``). Two limits then keep the step stable: it is no
        longer than ``MAX_POLYAK_STEP_FRACTION`` Polyak steps, so it cannot
        overshoot the constraint's target, and no longer than
        ``MAX_UPDATE_NORM`` in latent space.

        Parameters
        ----------
        per_batch_loss : torch.Tensor
            Each conformer's loss, shape (batch,).
        base_grad : torch.Tensor
            Gradient of each conformer's loss with respect to its latents,
            divided by ``REFERENCE_BATCH_SIZE``, shape (batch, 1, 24, 24).
        time_scale : float
            Time-dependent guidance weight for this step.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The update to add to the latents, same shape as base_grad, and
            the per-conformer loss scale, shape (batch, 1, 1, 1).
        """
        # Calculate per-sample loss scaling
        mean_loss = per_batch_loss.mean()
        if mean_loss > MIN_MEAN_LOSS_FOR_SCALING:
            loss_scale = per_batch_loss / mean_loss
        else:
            # When mean loss is very small, use a uniform scale
            loss_scale = torch.ones_like(per_batch_loss)

        # Prevent extreme scaling
        loss_scale = torch.clamp(loss_scale, max=MAX_LOSS_SCALE)

        # how far each conformer moves down its (scaled) gradient
        step_size = self.constraint_weight * time_scale * loss_scale

        # Never step past the Polyak step. The true gradient is
        # REFERENCE_BATCH_SIZE * base_grad, so in units of base_grad the Polyak
        # step loss / |gradient|^2 is loss / (REFERENCE_BATCH_SIZE * |base_grad|^2).
        # A conformer with no gradient does not move, whatever its step size.
        squared_grad_norm = rearrange(base_grad, "b c h w -> b (c h w)").pow(2).sum(dim=1)
        polyak_step_size = per_batch_loss / (REFERENCE_BATCH_SIZE * squared_grad_norm)
        max_step_size = MAX_POLYAK_STEP_FRACTION * polyak_step_size
        step_size = torch.where(squared_grad_norm > 0, torch.minimum(step_size, max_step_size), step_size)

        # Reshape to match the shape of the latents
        loss_scale = rearrange(loss_scale, "b -> b 1 1 1")
        update = -rearrange(step_size, "b -> b 1 1 1") * base_grad

        # Per-sample gradient norms
        grad_flat = rearrange(update, "b c h w -> b (c h w)")
        grad_norms = grad_flat.norm(dim=1, keepdim=True)

        # Compute per-sample clipping factors
        clip_factors = (MAX_UPDATE_NORM / (grad_norms + UPDATE_NORM_EPSILON)).clamp(max=1.0)
        clip_factors = rearrange(clip_factors, "b 1 -> b 1 1 1")

        # Apply clipping
        return update * clip_factors, loss_scale

    @deterministic_cudnn()
    def _per_conformer_loss_and_gradient(
        self, latents: torch.Tensor, timestep: int, n_steps: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate every conformer's loss and its gradient, a few conformers at a time.

        Backpropagating through the VAE decoder needs about 320 MB of GPU
        memory per conformer, so a whole sampling batch is done
        configs.VAE_DECODE_CHUNK_SIZE conformers at a time. Each
        conformer's loss depends only on its own distance map, so this does
        not change what is computed. cuDNN runs deterministically here (see
        starling.utilities.deterministic_cudnn), so identically seeded runs
        give identical guidance. Must be called with autograd enabled.

        Parameters
        ----------
        latents : torch.Tensor
            Latents in the diffusion model's scaled space, shape
            (batch, 1, 24, 24).
        timestep : int
            Current diffusion timestep.
        n_steps : int
            Total number of diffusion timesteps.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Each conformer's loss, shape (batch,), and the gradient of that
            loss with respect to its latents divided by REFERENCE_BATCH_SIZE,
            same shape as latents.
        """
        assert self.encoder_model is not None and self.latent_space_scaling_factor is not None

        losses = []
        gradients = []
        for chunk in torch.split(latents, configs.VAE_DECODE_CHUNK_SIZE):
            chunk_copy = chunk.clone().requires_grad_(True)
            distance_maps = self.encoder_model.decode(chunk_copy / self.latent_space_scaling_factor)
            distance_maps = symmetrize_distance_maps(distance_maps)
            chunk_loss, _ = self._loss_for_guidance(distance_maps, timestep, n_steps)

            # Differentiating the summed loss gives every conformer the gradient
            # of its own loss, whatever the batch size; see REFERENCE_BATCH_SIZE
            # for why it is then divided by that constant. The division also
            # makes a new tensor, so nothing here aliases a CUDA-graph buffer
            # that the next chunk's call would overwrite.
            gradients.append(torch.autograd.grad(chunk_loss.sum(), chunk_copy)[0] / REFERENCE_BATCH_SIZE)
            losses.append(chunk_loss.detach())

        return torch.cat(losses), torch.cat(gradients)

    def get_time_scale(self, timestep: int) -> float:
        """
        Get the time-dependent scaling factor.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.

        Returns
        -------
        float
            Guidance weight for this timestep under ``self.schedule``
            (1.0 throughout when the schedule is None).

        Raises
        ------
        ValueError
            If ``self.schedule`` has been set to an unknown value.
        """
        n_steps = self._require_n_steps()
        if self.schedule is None:
            return 1.0
        if self.schedule == "cosine":
            return self.cosine_weight(timestep, total_steps=n_steps)
        elif self.schedule == "bell_shaped":
            return self.bell_shaped_schedule(timestep)
        elif self.schedule == "linear":
            return 1.0 - (timestep / n_steps)
        raise ValueError(f"schedule must be one of {VALID_SCHEDULES}; got {self.schedule!r}")


class BondConstraint(Constraint):
    def __init__(self, bond_length=3.81, tolerance=0.0, force_constant=2.0, **kwargs):
        super().__init__(**kwargs)
        self.bond_length = bond_length
        self.tolerance = tolerance
        self.force_constant = force_constant

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute bond loss based on distance maps.
        This loss penalizes deviations from the ideal bond length
        (``bond_length``, 3.81 Å by default) with a harmonic potential. Only
        deviations beyond ``tolerance`` are penalized (a flat bottom); the
        default tolerance of 0.0 Å means there is no flat bottom.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Pre-computed distance maps from the latents

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Per-batch loss and mean loss
        """

        distance_maps = distance_maps[:, 0, : self.sequence_length, : self.sequence_length]

        # Take the one off diagonal
        bonds = torch.diagonal(distance_maps, offset=1, dim1=1, dim2=2)

        # Calculate deviation from the ideal bond length
        deviation = torch.abs(bonds - self.bond_length)

        # Apply flat-bottom: only penalize deviations beyond tolerance
        excess = torch.nn.functional.relu(deviation - self.tolerance)

        # Calculate harmonic potential for the excess deviation
        per_batch_loss = (0.5 * self.force_constant * excess**2).mean(dim=1)

        return per_batch_loss, per_batch_loss.mean()


class StericClashConstraint(Constraint):
    def __init__(self, steric_clash_definition=5.0, force_constant=2.0, **kwargs):
        super().__init__(**kwargs)
        self.steric_clash_definition = steric_clash_definition
        self.force_constant = force_constant

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute steric clash loss based on distance maps.
        This loss penalizes distances below a certain threshold (default 5.0 Å)
        and applies a flat-bottom potential for distances below this threshold.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Pre-computed distance maps from the latents

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Per-batch loss and mean loss. Both are zero for sequences of two
            or fewer residues, which have no residue pairs to check.
        """
        mask = torch.triu(
            torch.ones(self.sequence_length, self.sequence_length, device=distance_maps.device),
            diagonal=2,
        )

        distance_maps = distance_maps[:, :, : self.sequence_length, : self.sequence_length]

        # Calculate the deviation from steric_clash_definition (only when distances are smaller)
        deviation = torch.relu(self.steric_clash_definition - distance_maps)

        # Apply harmonic potential formula: 0.5 * force_constant * deviation^2
        steric_clash = 0.5 * self.force_constant * deviation**2

        # Apply mask to consider only upper triangle without diagonals
        steric_clash = steric_clash * mask

        # Sum across all residue pairs and normalize
        steric_clash = reduce(steric_clash, "b c h w -> b", "sum")
        normalization_factor = mask.sum()

        # with two or fewer residues no pair is |i - j| >= 2 apart, so the
        # (all-zero) loss must not be divided by a pair count of zero, which
        # would turn the guided latents into NaN
        if normalization_factor == 0:
            return steric_clash, steric_clash.mean()

        per_batch_loss = steric_clash / normalization_factor

        return per_batch_loss, per_batch_loss.mean()


class HelicityConstraint(Constraint):
    """
    Bias a region of the sequence towards an alpha-helix.

    The constraint works in two places, because STARLING's distance maps
    cannot hold the local geometry of a helix. The VAE that decodes them was
    trained on Mpipi-GG simulations, which have no helices, and a true helix
    passed through it comes back with residues i and i+3 about 7.4 A apart
    rather than 5.05 A.

    1. During sampling, guidance pulls every pair of residues in the region
       towards its distance in an ideal alpha-helix
       (:func:`starling.utilities.helix_dm`). This gives the region the
       length and thickness of a helix in the distance maps, and lets the
       rest of the chain arrange itself around a helix-sized segment, but
       distances between residues fewer than about five apart stay longer
       than a helix's (i to i+3 reaches about 7.3 A).
    2. When 3D structures are made (``generate(return_structures=True)``),
       the region is rebuilt as an ideal right-handed alpha-helix
       (:func:`starling.structure.helix.build_helices`) and held there
       during relaxation (``helical_regions`` of
       :func:`starling.minimizer.relax_conformations`). The structures
       therefore have real helices; the distance maps are left as sampled.

    Structures built later from the distance maps alone
    (``Ensemble.build_ensemble_trajectory()``, or ``starling2pdb``) do not
    know about the constraint and have no helix.
    """

    def __init__(
        self,
        resid_start,
        resid_end,
        tolerance=0.0,
        force_constant=2.0,
        iterations=DEFAULT_HELICITY_ITERATIONS,
        guidance_start=DEFAULT_HELICITY_GUIDANCE_START,
        **kwargs,
    ):
        """Create constraint pushing a region towards ideal helical distances.

        Parameters
        ----------
        resid_start : int
            Index of the first residue in the helical region. Indices are
            0-based (the first residue is 0).
        resid_end : int
            Index one past the last residue in the helical region (the region
            is ``resid_start`` to ``resid_end - 1`` inclusive, like a Python
            slice). The region must lie within the sequence and contain at
            least two residues; this is checked when the sampler initializes
            the constraint. Regions of fewer than four residues (less than
            one turn) are guided but not built as helices in 3D structures.
        tolerance : float, default=0.0
            Allowed deviation (Angstroms) from the helical distance before a
            penalty applies.
        force_constant : float, default=2.0
            Force constant for the harmonic potential.
        iterations : int, default=DEFAULT_HELICITY_ITERATIONS
            Number of gradient iterations per guided step (see
            :class:`Constraint`). A helix needs more than the single
            iteration other constraints use, because the diffusion model
            works against it.
        guidance_start : float, default=DEFAULT_HELICITY_GUIDANCE_START
            Normalized timestep to start applying guidance (0.0 = beginning).
            Unlike other constraints this defaults to half-way through
            sampling, which is when the model settles local structure;
            starting earlier costs more and gives the same helices.
        **kwargs
            Additional parameters passed to parent Constraint class
        """
        super().__init__(iterations=iterations, guidance_start=guidance_start, **kwargs)

        self.resid_start = resid_start
        self.resid_end = resid_end
        self.tolerance = tolerance
        self.force_constant = force_constant

        # These will be initialized when the model is available
        self.helix_ref = None
        self.mask = None
        self.weights = None

    def helical_regions(self) -> list[tuple[int, int]]:
        """
        The region this constraint asks to be built as a helix in 3D structures.

        Returns
        -------
        list of (int, int)
            ``[(resid_start, resid_end)]``, 0-based with the end exclusive.
        """
        return [(self.resid_start, self.resid_end)]

    def _setup_constraint(self):
        """Check the helical region fits the sequence, then set up device-specific tensors."""
        # a region needs at least two residues to contain a pair; with fewer the
        # mask is empty and the loss would divide by zero
        if self.resid_start < 0 or self.resid_end > self.sequence_length or self.resid_end - self.resid_start < 2:
            raise ValueError(
                f"HelicityConstraint region resid_start={self.resid_start}, resid_end={self.resid_end} does not fit "
                f"a sequence of {self.sequence_length} residues. Indices are 0-based and resid_end is exclusive, so "
                f"0 <= resid_start, resid_end <= {self.sequence_length} and resid_end - resid_start >= 2 are required."
            )
        if self.encoder_model is None:
            return
        if self.device is None:
            raise RuntimeError("Constraint device is unavailable before initialization")

        # Create helix reference
        self.helix_ref = torch.from_numpy(helix_dm(L=384)).to(self.device)

        # Create mask
        self.mask = torch.zeros((384, 384), device=self.device)
        self.mask[self.resid_start : self.resid_end, self.resid_start : self.resid_end] = torch.triu(
            torch.ones((self.resid_end - self.resid_start, self.resid_end - self.resid_start)),
            diagonal=1,
        )

        # Weight every pair by the inverse of its helical distance, so the many
        # short distances that define a helix count for as much as the few
        # long ones, whose deviations in Angstroms are larger
        self.weights = 1.0 / (self.helix_ref + 1e-2)

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the helicity loss for uncropped distance maps.

        The loss is a harmonic penalty on each pair's deviation from its
        ideal alpha-helix distance, averaged over every pair of residues in
        the region with each pair weighted by the inverse of its helical
        distance (``self.weights``).

        Parameters
        ----------
        distance_maps : torch.Tensor
            Distance maps in Angstroms, shape (batch, 1, 384, 384).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Per-batch loss and mean loss, in Angstroms squared times the
            force constant.
        """
        if self.helix_ref is None or self.mask is None or self.weights is None:
            raise RuntimeError("HelicityConstraint must be initialized first")
        # Calculate deviation from reference helix
        deviation = torch.abs(distance_maps - self.helix_ref)

        # Apply flat-bottom potential: only penalize deviations beyond tolerance
        excess = torch.nn.functional.relu(deviation - self.tolerance)

        # Calculate harmonic potential for the excess deviation, as a weighted
        # mean over the pairs in the region
        pair_weights = self.weights * self.mask
        region_loss = 0.5 * self.force_constant * (excess**2) * pair_weights
        normalization_factor = pair_weights.sum()
        per_batch_loss = reduce(region_loss, "b c h w -> b", "sum") / normalization_factor

        # Return per-batch and mean loss
        return per_batch_loss, per_batch_loss.mean()


class StructureConstraint(Constraint):
    """
    Hold parts of the sequence in a known folded structure (EXPERIMENTAL).

    .. warning::

       This constraint is experimental, and how it is used may change. The
       folded parts are held as they are in the known structure (to a few
       tenths of an Angstrom in the 3D structures). How the disordered
       regions interact with them has not been validated: STARLING was
       trained on disordered proteins alone, so attraction between a
       disordered region and a folded domain is likely to be
       under-represented. Check an ensemble against something you trust
       before relying on it.

    The constraint takes a :class:`~starling.structure.template.StructureTemplate`:
    a full sequence, and the rigid groups in it whose C-alpha coordinates
    are known (folded domains, usually read from a PDB file with
    :meth:`from_pdb`). The rest of the sequence is disordered and is
    generated around the folded parts. Like :class:`HelicityConstraint` it
    works in two places, because STARLING's distance maps can only hold a
    folded domain approximately.

    1. During sampling, guidance pulls every pair of residues in the same
       rigid group towards its distance in the known structure. The
       domain's block of the distance maps ends up within 2-3 A (RMSD) of
       the structure's distances, and the disordered residues are denoised
       around a domain of about the right size and shape.
    2. When 3D structures are made (``generate(return_structures=True)``),
       the exact distances are written into the maps before they are
       turned into coordinates, the known coordinates are superimposed on
       each group, and the groups are held rigid while the disordered
       residues relax around them (``rigid_groups`` of
       :func:`starling.minimizer.relax_conformations`). The structures
       therefore hold each domain to a few tenths of an Angstrom; the
       distance maps are left as sampled.

    Different rigid groups are guided, built and held separately, so they
    are free to move relative to one another.

    Occasionally (1 conformation in 100 for ubiquitin between two tails) a
    disordered region is caught against the domain it is joined to and
    relaxation leaves a bond or two about 6 A long.
    ``generate(remove_errors=True)`` finds and replaces such conformations.

    Structures built later from the distance maps alone
    (``Ensemble.build_ensemble_trajectory()``, or ``starling2pdb``) do not
    know about the constraint and hold the folded parts only approximately.
    """

    def __init__(
        self,
        template: StructureTemplate,
        force_constant: float = 2.0,
        iterations: int = DEFAULT_STRUCTURE_ITERATIONS,
        **kwargs: Any,
    ) -> None:
        """Create a constraint holding the rigid groups of a template in their known shape.

        Parameters
        ----------
        template : StructureTemplate
            The full sequence and the rigid groups in it (see
            :mod:`starling.structure.template`). ``generate()`` must be
            given this sequence, ``template.sequence``.
        force_constant : float, default=2.0
            Force constant for the harmonic potential.
        iterations : int, default=DEFAULT_STRUCTURE_ITERATIONS
            Number of gradient iterations per guided step (see
            :class:`Constraint`). A folded domain needs more than the single
            iteration other constraints use, because the diffusion model
            works against it.
        **kwargs
            Additional parameters passed to parent Constraint class

        Raises
        ------
        TypeError
            If ``template`` is not a StructureTemplate.
        """
        super().__init__(iterations=iterations, **kwargs)
        if not isinstance(template, StructureTemplate):
            raise TypeError(f"template must be a StructureTemplate, got {type(template).__name__}")

        self.template = template
        self.force_constant = force_constant

        # These will be initialized when the model is available
        self.reference: torch.Tensor | None = None
        self.mask: torch.Tensor | None = None

    @classmethod
    def from_pdb(
        cls,
        pdb_path: str | os.PathLike[str],
        chain: str | None = None,
        n_terminal: str = "",
        c_terminal: str = "",
        loops: Mapping[int, str] | None = None,
        domains: Sequence[tuple[int, int]] | None = None,
        **kwargs: Any,
    ) -> "StructureConstraint":
        """
        Create the constraint from one chain of a PDB file (EXPERIMENTAL).

        See the warning on :class:`StructureConstraint`. The chain's residues are held in the shape they have in the file,
        and disordered residues can be added to them; see
        :func:`starling.structure.template.structure_template_from_pdb`,
        which this calls.

        Parameters
        ----------
        pdb_path : str or os.PathLike
            Path to a PDB file. Its first model is used, and only C-alpha
            atoms are read.
        chain : str, optional
            Identifier of the chain to use. Needed only if the file holds
            more than one protein chain.
        n_terminal : str, default=""
            Sequence of a disordered tail to add before the chain.
        c_terminal : str, default=""
            Sequence of a disordered tail to add after the chain.
        loops : dict of int to str, optional
            Disordered loops to add, as {residue number: sequence}: each
            loop goes between the residue with that number (as numbered in
            the PDB file) and the next one.
        domains : list of (int, int), optional
            The folded domains of the chain, each as (first, last) residue
            numbers as in the PDB file, both included. Each is held rigid on
            its own, and residues outside every domain are treated as
            disordered. By default the whole chain is one rigid body.
        **kwargs
            Passed on to :class:`StructureConstraint` (``force_constant``,
            ``iterations``, ``constraint_weight``, ...).

        Returns
        -------
        StructureConstraint
            The constraint. Its ``sequence`` is the full sequence to give
            to ``generate()``.
        """
        template = structure_template_from_pdb(
            pdb_path, chain=chain, n_terminal=n_terminal, c_terminal=c_terminal, loops=loops, domains=domains
        )
        return cls(template, **kwargs)

    @property
    def sequence(self) -> str:
        """str: The full sequence the constraint applies to; give this to ``generate()``."""
        return self.template.sequence

    def rigid_groups(self) -> list[RigidGroup]:
        """
        The folded regions this constraint asks to be put into 3D structures.

        Returns
        -------
        list of RigidGroup
            The template's rigid groups.
        """
        return list(self.template.rigid_groups)

    def required_sequence(self) -> str | None:
        """
        The sequence this constraint can only be used with.

        Returns
        -------
        str
            The template's sequence.
        """
        return self.template.sequence

    def _setup_constraint(self) -> None:
        """Check the template fits the sequence being generated, then set up device-specific tensors."""
        if self.sequence_length != len(self.template.sequence):
            raise ValueError(
                f"StructureConstraint was made for a sequence of {len(self.template.sequence)} residues but is being "
                f"used to generate one of {self.sequence_length}. Pass the constraint's own sequence "
                "(constraint.sequence) to generate()."
            )
        if self.encoder_model is None:
            return
        if self.device is None:
            raise RuntimeError("Constraint device is unavailable before initialization")

        # the reference distance of every pair of residues in the same rigid
        # group, and a mask that picks each of those pairs out once
        self.reference = torch.zeros((DISTANCE_MAP_SIZE, DISTANCE_MAP_SIZE), device=self.device)
        self.mask = torch.zeros((DISTANCE_MAP_SIZE, DISTANCE_MAP_SIZE), device=self.device)
        for group in self.template.rigid_groups:
            indices = torch.tensor(group.indices, device=self.device)
            distances = torch.as_tensor(group.reference_distances(), dtype=torch.float32, device=self.device)
            self.reference[indices[:, None], indices[None, :]] = distances
            self.mask[indices[:, None], indices[None, :]] = torch.triu(torch.ones_like(distances), diagonal=1)

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the structure loss for uncropped distance maps.

        The loss is a harmonic penalty on each pair's deviation from its
        distance in the known structure, averaged over every pair of
        residues that are in the same rigid group.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Distance maps in Angstroms, shape (batch, 1, 384, 384).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Per-batch loss and mean loss, in Angstroms squared times the
            force constant.
        """
        if self.reference is None or self.mask is None:
            raise RuntimeError("StructureConstraint must be initialized first")
        deviation = (distance_maps - self.reference) * self.mask
        pair_loss = 0.5 * self.force_constant * deviation**2
        per_batch_loss = reduce(pair_loss, "b c h w -> b", "sum") / self.mask.sum()

        # Return per-batch and mean loss
        return per_batch_loss, per_batch_loss.mean()


class DistanceConstraint(Constraint):
    def __init__(self, resid1, resid2, target, tolerance=0.0, force_constant=2.0, **kwargs):
        """Create constraint for distance between two residues.

        Parameters
        ----------
        resid1, resid2 : int
            Indices of the two residues. Indices are 0-based (the first
            residue is 0) and must lie within the sequence; this is checked
            when the sampler initializes the constraint.
        target : float
            Target distance between the two residues in Angstroms.
        tolerance : float, default=0.0
            Allowed deviation from target (Angstroms) before penalty applies.
        force_constant : float, default=2.0
            Force constant for the harmonic potential.
        **kwargs
            Additional parameters passed to parent Constraint class
        """
        super().__init__(**kwargs)
        self.resid1 = resid1
        self.resid2 = resid2
        self.target = target
        self.tolerance = tolerance
        self.force_constant = force_constant

    def _setup_constraint(self):
        """Check both residue indices lie within the sequence being sampled."""
        for resid in (self.resid1, self.resid2):
            if not 0 <= resid < self.sequence_length:
                raise ValueError(
                    f"DistanceConstraint residue index {resid} is outside a sequence of {self.sequence_length} "
                    f"residues. Indices are 0-based, so they must lie between 0 and {self.sequence_length - 1}."
                )

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Extract distances between specified residues
        distances = distance_maps[:, :, self.resid1, self.resid2]

        # Calculate deviation from target
        deviation = torch.abs(distances - self.target)

        # Apply flat-bottom: only penalize deviations beyond tolerance
        excess = torch.nn.functional.relu(deviation - self.tolerance)

        # Calculate harmonic potential for the excess deviation
        per_batch_loss = 0.5 * self.force_constant * excess**2

        per_batch_loss = rearrange(per_batch_loss, "b 1 -> b")

        return per_batch_loss, per_batch_loss.mean()


class RgConstraint(Constraint):
    def __init__(self, target, tolerance=0.0, force_constant=2.0, **kwargs):
        """Create constraint for radius of gyration (Rg).

        Parameters
        ----------
        target : float
            Target Rg value in Angstroms
        tolerance : float, default=0.0
            Allowed deviation from target before penalty applies
        force_constant : float, default=2.0
            Force constant for the harmonic potential
        **kwargs
            Additional parameters passed to parent Constraint class
        """
        super().__init__(**kwargs)
        self.target = target
        self.tolerance = tolerance
        self.force_constant = force_constant

    def __compute_rg(self, distance_maps: torch.Tensor) -> torch.Tensor:
        """Calculate radius of gyration from distance maps.

        Rg = sqrt(sum(d_ij^2) / (2*N^2)) where d_ij are pairwise distances.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Protein distance maps

        Returns
        -------
        torch.Tensor
            Calculated Rg values for each protein in the batch
        """
        sequence_length = torch.tensor(self.sequence_length, device=self.device)
        distance_maps = distance_maps[:, :, : self.sequence_length, : self.sequence_length]

        squared_distances = torch.square(distance_maps)

        distances = reduce(squared_distances, "b c h w -> b", "sum")
        rg_vals = torch.sqrt(distances / (2 * torch.pow(sequence_length, 2)))
        return rg_vals

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute loss based on deviation from target Rg.

        Parameters
        ----------
        distance_maps : torch.Tensor
            Pre-computed distance maps from the latents

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Per-batch loss and mean loss
        """
        predicted_rg = self.__compute_rg(distance_maps)

        # Calculate deviation from target
        deviation = torch.abs(predicted_rg - self.target)

        # Apply flat-bottom: only penalize deviations beyond tolerance
        excess = torch.nn.functional.relu(deviation - self.tolerance)

        # Calculate harmonic potential for the excess deviation
        per_batch_loss = 0.5 * self.force_constant * excess**2

        return per_batch_loss, per_batch_loss.mean()


class ReConstraint(Constraint):
    def __init__(self, target, tolerance=0.0, force_constant=2.0, **kwargs):
        """Create constraint for end-to-end distance."""
        super().__init__(**kwargs)
        self.target = target
        self.tolerance = tolerance
        self.force_constant = force_constant

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        distances = distance_maps[:, 0, 0, self.sequence_length - 1]

        # Calculate deviation from target
        deviation = torch.abs(distances - self.target)

        # Apply flat-bottom: only penalize deviations beyond tolerance
        excess = torch.nn.functional.relu(deviation - self.tolerance)

        # Calculate harmonic potential for the excess deviation
        per_batch_loss = 0.5 * self.force_constant * excess**2

        return per_batch_loss, per_batch_loss.mean()


class MultiConstraint(Constraint):
    """Combines multiple constraints into a single optimization step."""

    def __init__(
        self,
        constraints,
        schedule="cosine",
        verbose=True,
    ):
        """
        Combine constraints so their losses are applied as one guidance step.

        Each sub-constraint's loss is weighted by its own
        ``constraint_weight`` and only counts at timesteps inside its own
        ``guidance_start``/``guidance_end`` window. The time-dependent
        schedule and verbosity come from this MultiConstraint; the
        sub-constraints' own ``schedule`` and ``verbose`` settings are
        ignored (with a warning if any schedule differs from this one's).
        At each step the combined loss gets as many gradient iterations as
        the sub-constraint that asks for the most (``iterations``) among
        those whose guidance window the step is in, so a HelicityConstraint
        in a list is guided as hard as it is on its own.

        Each sub-constraint also keeps its own ``fraction_of_conformers``:
        ``generate()`` applies each one to the first so-many conformers of
        the ensemble, so the conformers a constraint with a smaller fraction
        is applied to are among those a constraint with a larger fraction
        is applied to (see :func:`split_conformers_by_constraint`).

        Parameters
        ----------
        constraints : list
            List of constraint objects to combine
        schedule : {"cosine", "bell_shaped", "linear"} or None, default="cosine"
            Time schedule applied to the combined guidance (see
            :class:`Constraint`).
        verbose : bool
            Whether to print debug info
        """
        super().__init__(
            schedule=schedule,
            verbose=verbose,
            iterations=max((constraint.iterations for constraint in constraints), default=1),
        )

        ignored_schedules = [type(constraint).__name__ for constraint in constraints if constraint.schedule != schedule]
        if ignored_schedules:
            warnings.warn(
                f"MultiConstraint applies its own schedule ({schedule!r}); the different schedules set on "
                f"{', '.join(ignored_schedules)} are ignored.",
                stacklevel=2,
            )

        self.constraints = constraints
        self.constraint_weights = [constraint.constraint_weight for constraint in constraints]

        self.guidance_starts = [constraint.guidance_start for constraint in constraints]
        self.guidance_ends = [constraint.guidance_end for constraint in constraints]

    def with_constraints(self, constraints: list[Constraint]) -> "MultiConstraint":
        """
        A MultiConstraint like this one that combines a different list of constraints.

        Parameters
        ----------
        constraints : list of Constraint
            The constraints to combine, usually some of this one's.

        Returns
        -------
        MultiConstraint
            A new MultiConstraint with this one's schedule and verbosity.
        """
        with warnings.catch_warnings():
            # this MultiConstraint already warned about schedules it ignores
            warnings.simplefilter("ignore")
            return MultiConstraint(constraints, schedule=self.schedule, verbose=self.verbose)

    def helical_regions(self) -> list[tuple[int, int]]:
        """
        Regions the combined constraints ask to be built as helices in 3D structures.

        Returns
        -------
        list of (int, int)
            Every sub-constraint's helical regions, as (start, end) residue
            indices, 0-based with end exclusive.
        """
        return [region for constraint in self.constraints for region in constraint.helical_regions()]

    def rigid_groups(self) -> list[RigidGroup]:
        """
        Folded regions the combined constraints ask to be put into 3D structures.

        Returns
        -------
        list of RigidGroup
            Every sub-constraint's rigid groups.
        """
        return [group for constraint in self.constraints for group in constraint.rigid_groups()]

    def required_sequence(self) -> str | None:
        """
        The sequence the combined constraints can only be used with, if there is one.

        Returns
        -------
        str or None
            The sequence the sub-constraints need, or None if none of them
            needs a particular one.

        Raises
        ------
        ValueError
            If two sub-constraints need different sequences.
        """
        sequences = {constraint.required_sequence() for constraint in self.constraints} - {None}
        if len(sequences) > 1:
            raise ValueError("the constraints in a MultiConstraint were made for different sequences")
        return sequences.pop() if sequences else None

    def initialize(self, encoder_model, latent_space_scaling_factor, n_steps, sequence_length):
        """Initialize all constraints with the model parameters."""
        super().initialize(encoder_model, latent_space_scaling_factor, n_steps, sequence_length)

        # Initialize all subconstraints
        for constraint in self.constraints:
            constraint.initialize(encoder_model, latent_space_scaling_factor, n_steps, sequence_length)

        # two StructureConstraints must not both claim a residue, and a helix
        # cannot be asked for inside a folded domain; both would otherwise only
        # fail once sampling is over and the 3D structures are being made
        in_rigid_group = [False] * sequence_length
        for group in validate_rigid_groups(self.rigid_groups(), sequence_length):
            for index in group.indices:
                in_rigid_group[index] = True
        for start, end in self.helical_regions():
            if any(in_rigid_group[max(start, 0) : end]):
                raise ValueError(
                    f"helical region ({start}, {end}) overlaps a folded domain held by a StructureConstraint; a residue "
                    "can be held by only one of them"
                )

        return self

    def compute_loss(self, distance_maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute weighted combination of all constraint losses."""
        if not self.constraints:
            raise ValueError("MultiConstraint requires at least one constraint")
        total_per_batch_loss = distance_maps.new_zeros(distance_maps.shape[0])
        total_loss = distance_maps.new_zeros(())

        for i, (constraint, weight) in enumerate(zip(self.constraints, self.constraint_weights)):
            # Get per-batch and mean loss from each constraint
            per_batch_loss, mean_loss = constraint.compute_loss(distance_maps)

            # Apply weight to both
            weighted_per_batch = weight * per_batch_loss
            weighted_loss = weight * mean_loss

            # Accumulate
            total_per_batch_loss = total_per_batch_loss + weighted_per_batch
            total_loss += weighted_loss

        return total_per_batch_loss, total_loss

    def _iterations_at(self, timestep: int, total_steps: int) -> int:
        """
        Number of gradient iterations to run at a guided step.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.
        total_steps : int
            Total number of diffusion steps.

        Returns
        -------
        int
            The most iterations any sub-constraint asks for among those
            whose guidance window contains this timestep, or 1 if none does
            (the combined loss is then zero and nothing moves).
        """
        active_iterations = [
            constraint.iterations
            for constraint in self.constraints
            if constraint.should_apply_guidance(timestep, total_steps)
        ]
        return max(active_iterations, default=1)

    def _loss_for_guidance(
        self, distance_maps: torch.Tensor, timestep: int, total_steps: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        losses = [
            constraint.compute_loss(distance_maps)[0] * weight
            for constraint, weight in zip(self.constraints, self.constraint_weights)
            if constraint.should_apply_guidance(timestep, total_steps)
        ]
        if not losses:
            per_batch = distance_maps.flatten(start_dim=1).sum(dim=1) * 0
            return per_batch, per_batch.mean()
        per_batch = torch.stack(losses).sum(dim=0)
        return per_batch, per_batch.mean()


def split_conformers_by_constraint(
    constraint: Constraint | None, n_conformers: int
) -> list[tuple[int, Constraint | None]]:
    """
    Divide the conformers of an ensemble into groups that share the same constraints.

    A constraint is applied to the first ``fraction_of_conformers`` of the
    conformers (see :meth:`Constraint.n_constrained_conformers`), and each
    constraint of a MultiConstraint to its own fraction. The conformers
    therefore fall into consecutive groups, each generated with the same
    constraints: with a HelicityConstraint at 0.2 and an RgConstraint at 0.5
    in a list and 100 conformers, conformers 0-19 have both, 20-49 have the
    RgConstraint alone, and 50-99 have neither. ``generate()`` generates
    each group as an ensemble of its own and joins them in this order.

    Putting every constraint on the first conformers makes the constrained
    sets nested, as in the example. For constraints that are applied to
    different conformers, generate the parts separately and join them.

    Parameters
    ----------
    constraint : Constraint or None
        The constraint guiding sampling (a MultiConstraint for several), or
        None for no constraint. Objects with no ``fraction_of_conformers``
        attribute are applied to every conformer.
    n_conformers : int
        Number of conformers in the ensemble.

    Returns
    -------
    list of (int, Constraint or None)
        For each group, in order, how many conformers it has (at least one)
        and the constraint to generate them with: ``constraint`` itself, a
        MultiConstraint holding those of its constraints that apply, or
        None where none does. The counts add up to n_conformers.

    Warns
    -----
    UserWarning
        If rounding leaves a constraint with a fraction above 0 applied to
        no conformer, or one with a fraction below 1 applied to all of them.
    """
    if constraint is None:
        return [(n_conformers, None)]

    members: list[Any] = list(constraint.constraints) if isinstance(constraint, MultiConstraint) else [constraint]

    # how many conformers, counted from the first, each constraint is applied to
    counts = []
    for member in members:
        if isinstance(member, MultiConstraint) and any(
            getattr(nested, "fraction_of_conformers", 1.0) != 1.0 for nested in member.constraints
        ):
            raise ValueError(
                "fraction_of_conformers is not supported on a constraint inside a MultiConstraint that is itself "
                "inside a MultiConstraint; put the constraints in one list"
            )
        fraction = float(getattr(member, "fraction_of_conformers", 1.0))
        n_constrained = getattr(member, "n_constrained_conformers", None)
        count = n_constrained(n_conformers) if callable(n_constrained) else n_conformers
        if (count == 0 and fraction > 0.0) or (count == n_conformers and fraction < 1.0):
            warnings.warn(
                f"{type(member).__name__} has fraction_of_conformers={fraction:g}, which for {n_conformers} "
                f"conformer(s) rounds to {count}: the constraint is applied to "
                f"{'none' if count == 0 else 'all'} of them.",
                stacklevel=2,
            )
        counts.append(count)

    # a group runs from one count to the next: the constraints applied to
    # its conformers are those whose count reaches past where it starts
    boundaries = sorted({0, n_conformers, *counts})
    groups: list[tuple[int, Constraint | None]] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        applied = [member for member, count in zip(members, counts) if count > start]
        group_constraint: Constraint | None
        if not applied:
            group_constraint = None
        elif len(applied) == len(members):
            group_constraint = constraint
        else:
            # only a MultiConstraint has more than one member, so only one can be applied in part
            assert isinstance(constraint, MultiConstraint)
            group_constraint = constraint.with_constraints(applied)
        groups.append((end - start, group_constraint))

    assert sum(size for size, _ in groups) == n_conformers, "every conformer has to be in exactly one group"
    return groups


def describe_conformer_groups(groups: Sequence[tuple[int, Constraint | None]]) -> str:
    """
    Say in words which conformers of an ensemble get which constraints.

    Parameters
    ----------
    groups : sequence of (int, Constraint or None)
        The groups :func:`split_conformers_by_constraint` returns.

    Returns
    -------
    str
        One line per group, giving its conformers (0-based, as they are
        ordered in the ensemble) and the names of its constraints.
    """
    lines = []
    start = 0
    for size, constraint in groups:
        if constraint is None:
            names = "no constraint"
        elif isinstance(constraint, MultiConstraint):
            names = ", ".join(type(member).__name__ for member in constraint.constraints)
        else:
            names = type(constraint).__name__
        lines.append(f"  conformers {start} to {start + size - 1}: {names}")
        start += size
    return "\n".join(lines)


class ConstraintLogger:
    def __init__(self, n_steps, verbose=True, update_freq=1):
        self.n_steps = n_steps
        self.verbose = verbose
        self.update_freq = update_freq
        self.constraint_data = {}
        self.progress_bar = None
        self.start_time = None
        self.steps_applied = 0  # Add a counter for steps where constraint was applied

    def setup(self):
        """
        Set up the progress bar for constraint logging.

        Initializes the tqdm progress bar if verbose mode is enabled and
        resets the step counter.
        """
        self.steps_applied = 0  # Reset counter
        if self.verbose:
            self.progress_bar = tqdm(
                desc="Applying constraints",
                position=1,
                leave=False,
            )

    def update(self, timestep, constraint_name, metrics):
        """
        Update logger with new constraint metrics.

        Parameters
        ----------
        timestep : int
            Current diffusion timestep.
        constraint_name : str
            Name of the constraint being logged.
        metrics : dict
            Dictionary containing constraint metrics (loss, scale, etc.).
        """
        if not self.verbose or self.progress_bar is None:
            return

        # Increment our internal counter of steps where constraint was applied
        self.steps_applied += 1

        # Store most recent data
        self.constraint_data[constraint_name] = metrics

        # Update the progress bar's position directly
        self.progress_bar.n = self.steps_applied

        # Create status message
        status_parts = []

        # Add constraint info
        for name, data in self.constraint_data.items():
            loss = data.get("loss", 0)
            grad_norm = data.get("grad_norm", 0)
            status_parts.append(f"{name[:3]} loss: {loss:.4f} grad: {grad_norm:.2f}")

        # Update status text and refresh
        self.progress_bar.set_postfix_str(" | ".join(status_parts))
        self.progress_bar.refresh()

    def close(self):
        """
        Close the progress bar and clean up.

        Closes the tqdm progress bar if it exists in verbose mode.
        """
        if self.verbose and self.progress_bar is not None:
            self.progress_bar.close()
