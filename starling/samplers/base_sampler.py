"""
The base class every STARLING sampler derives from.

All of STARLING's samplers generate conformations the same way: start from
Gaussian noise in the VAE's latent space, repeatedly ask the diffusion model
how much noise the latents contain and remove some of it, then decode the
clean latents into distance maps. The samplers differ only in which
timesteps they visit and in how one step turns the model's noise prediction
into less noisy latents.

BaseSampler implements everything they share (encoding the sequence,
drawing the initial noise, the denoising loop, constraint guidance, progress
bars and decoding). Each sampler subclasses it, sets ``self.timesteps`` and
implements ``denoising_step()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Final

import torch
from tqdm.auto import tqdm

from starling import configs
from starling.data.tokenizer import StarlingTokenizer
from starling.inference.constraints import ConstraintLogger
from starling.samplers.sampler_utilities import MINIMUM_SIGNAL_SCALE, check_conformation_count
from starling.utilities import MODEL_FLOAT32_MATMUL_PRECISION, float32_matmul_precision

if TYPE_CHECKING:
    from starling.inference.constraints import Constraint
    from starling.models.diffusion import DiffusionModel
    from starling.models.vae import VAE

# Shape of one conformation's latent (channels, height, width): the VAE
# compresses a 384 x 384 distance map into a single 24 x 24 channel
LATENT_SHAPE: Final[tuple[int, int, int]] = (1, 24, 24)

# tqdm rows for the progress bars: generate() draws its per-sequence bar on row
# 0 and the per-step bar sits below it. ConstraintLogger always draws its
# "Applying constraints" bar on row 1, so while that bar is shown the per-step
# bar moves down a row rather than being drawn over it.
PER_STEP_PROGRESS_BAR_POSITION: Final[int] = 1
CONSTRAINT_PROGRESS_BAR_POSITION: Final[int] = 1


class BaseSampler(ABC):
    """
    Shared machinery for sampling distance maps from a STARLING diffusion model.

    Subclasses must set ``name`` and fill ``self.timesteps`` in their
    constructor, and implement ``denoising_step()``.

    Attributes
    ----------
    name : str
        Name used in progress bars and error messages.
    supports_constraints : bool
        Whether ``sample()`` accepts a constraint to guide sampling.
    timesteps : list of int
        The timestep each step starts from (where the model is evaluated),
        noisiest first. One entry per step.
    """

    name: ClassVar[str]
    supports_constraints: ClassVar[bool] = True

    def __init__(
        self,
        ddpm_model: DiffusionModel,
        encoder_model: VAE,
        ionic_strength: float = configs.DEFAULT_IONIC_STRENGTH,
        generator: torch.Generator | None = None,
    ) -> None:
        """
        Set up the parts every sampler needs.

        Parameters
        ----------
        ddpm_model : DiffusionModel
            The trained diffusion model, which provides the noise predictor
            and its noise schedule.
        encoder_model : VAE
            The trained VAE, used to decode latents into distance maps.
        ionic_strength : float, optional
            Ionic strength in mM to condition the model on. Default
            configs.DEFAULT_IONIC_STRENGTH (150 mM).
        generator : torch.Generator or None, optional
            Generator on the model's device that every random number the
            sampler draws comes from. Default None, which draws from torch's
            global generator.
        """
        self.ddpm_model = ddpm_model
        self.encoder_model = encoder_model
        self.device = ddpm_model.device
        self.generator = generator
        self.tokenizer = StarlingTokenizer()
        # float32 whatever type it arrives as: a numpy float64 would otherwise
        # make a float64 tensor, which the float32 model rejects (and MPS lacks)
        self.ionic_strength = torch.tensor([[float(ionic_strength)]], dtype=torch.float32, device=self.device)

        self.num_timesteps: int = ddpm_model.num_timesteps
        self.latent_space_scaling_factor = ddpm_model.latent_space_scaling_factor

        # every sampler does its step arithmetic in float32 on the model's device
        self.alphas_cumprod = ddpm_model.alphas_cumprod.detach().to(device=self.device, dtype=torch.float32)

        # set by each subclass
        self.timesteps: list[int] = []

        # while a constraint is guiding sampling, predict_noise() keeps the
        # clean latents implied by its latest prediction here
        self._track_clean_estimate: bool = False
        self._clean_estimate: torch.Tensor | None = None

    @property
    def n_steps(self) -> int:
        """Number of denoising steps one call to sample() takes."""
        return len(self.timesteps)

    def encode_sequence(self, sequence: str) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Turn a sequence into the context the diffusion model is conditioned on.

        Parameters
        ----------
        sequence : str
            Amino acid sequence.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            The sequence (and ionic strength) context and its attention mask,
            each for a batch of one sequence.
        """
        tokens = torch.tensor([self.tokenizer.encode(sequence)], device=self.device)
        attention_mask = torch.ones_like(tokens, dtype=torch.bool)
        context = self.ddpm_model.sequence2labels(tokens, attention_mask, self.ionic_strength)
        return context, attention_mask

    def predict_noise(
        self,
        latents: torch.Tensor,
        timestep: int,
        context: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict the noise in a batch of latents at one timestep.

        Parameters
        ----------
        latents : torch.Tensor
            Noisy latents, shape (batch, 1, 24, 24).
        timestep : int
            Timestep (noise level) of the latents.
        context : torch.Tensor
            Sequence context from encode_sequence().
        attention_mask : torch.Tensor
            Attention mask from encode_sequence().

        Returns
        -------
        torch.Tensor
            Predicted noise, same shape as latents, in float32 whatever
            precision the network runs in. It is always a new tensor, never
            the model's own output buffer.
        """
        batched_timesteps = torch.full((latents.shape[0],), timestep, device=latents.device, dtype=torch.long)
        predicted_noise: torch.Tensor = self.ddpm_model.model(latents, batched_timesteps, context, attention_mask)
        # Always return a copy. Under torch.compile(mode="reduce-overhead") the
        # output lives in a CUDA-graph buffer that the model's next call
        # overwrites without any error, which silently corrupted the earlier
        # predictions PLMS keeps and averages.
        predicted_noise = predicted_noise.to(dtype=torch.float32, copy=True)

        if self._track_clean_estimate:
            self._clean_estimate = self._estimate_clean_latents(latents, predicted_noise, timestep)
        return predicted_noise

    def _estimate_clean_latents(
        self, latents: torch.Tensor, predicted_noise: torch.Tensor, timestep: int
    ) -> torch.Tensor | None:
        """
        Estimate the clean latents a noise prediction implies.

        Noisy latents are sqrt(alpha_bar) * clean + sqrt(1 - alpha_bar) * noise
        (Eq. 4 of Ho et al. (2020), arXiv:2006.11239), so the clean latents
        follow from the predicted noise. This is the estimate constraints
        evaluate their loss on.

        Parameters
        ----------
        latents : torch.Tensor
            Noisy latents, shape (batch, 1, 24, 24).
        predicted_noise : torch.Tensor
            Noise predicted for them, same shape.
        timestep : int
            Timestep (noise level) of the latents.

        Returns
        -------
        torch.Tensor or None
            The estimated clean latents, same shape as latents, or None at
            timesteps where sqrt(alpha_bar) is below MINIMUM_SIGNAL_SCALE:
            dividing by it there amplifies errors in the predicted noise more
            than 100-fold, so the estimate is not usable (only DDPM visits
            these timesteps, at the very start of sampling).
        """
        alpha_bar = self.alphas_cumprod[timestep]
        if alpha_bar.sqrt() < MINIMUM_SIGNAL_SCALE:
            return None
        return (latents - (1.0 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()

    def _guide(
        self,
        constraint: Constraint,
        latents: torch.Tensor,
        step_index: int,
        logger: ConstraintLogger | None,
    ) -> torch.Tensor:
        """
        Let a constraint guide the latents a denoising step has just produced.

        The constraint is given the clean latents estimated during the step
        to evaluate its loss on (see Constraint.guide()). Constraint objects
        that only have the older apply() method are handed the noisy latents
        themselves, as before.

        Parameters
        ----------
        constraint : Constraint
            The constraint guiding sampling.
        latents : torch.Tensor
            Latents the step produced, shape (batch, 1, 24, 24).
        step_index : int
            Which step this is; it started from self.timesteps[step_index].
        logger : ConstraintLogger or None
            Logger for the constraint's progress bar.

        Returns
        -------
        torch.Tensor
            The guided latents, same shape as latents. They are unchanged if
            the step had no usable clean estimate (see
            _estimate_clean_latents()).
        """
        timestep = self.timesteps[step_index]
        if not hasattr(constraint, "guide"):
            return constraint.apply(latents, timestep, logger=logger)

        if self._clean_estimate is None:
            return latents

        # How much of a clean latent the produced latents contain: sqrt(alpha_bar)
        # of the timestep the next step starts from, or all of it after the
        # final step, which lands on the clean latents themselves
        signal_scale: torch.Tensor | float = 1.0
        if step_index + 1 < self.n_steps:
            signal_scale = self.alphas_cumprod[self.timesteps[step_index + 1]].sqrt()

        return constraint.guide(latents, self._clean_estimate, signal_scale, timestep, logger=logger)

    @abstractmethod
    def denoising_step(
        self,
        latents: torch.Tensor,
        step_index: int,
        context: torch.Tensor,
        attention_mask: torch.Tensor,
        history: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        Take one denoising step, starting from timestep self.timesteps[step_index].

        Parameters
        ----------
        latents : torch.Tensor
            Latents at the start of the step, shape (batch, 1, 24, 24).
        step_index : int
            Which step this is (0 for the first, noisiest step).
        context : torch.Tensor
            Sequence context from encode_sequence().
        attention_mask : torch.Tensor
            Attention mask from encode_sequence().
        history : list of torch.Tensor
            Somewhere multistep samplers can keep what earlier steps of this
            trajectory computed. It is empty at the start of every call to
            sample(), and samplers that do not need it ignore it.

        Returns
        -------
        torch.Tensor
            Latents at the end of the step.
        """

    def _start_guidance(
        self,
        constraint: Constraint | None,
        sequence_length: int,
        show_progress_bar: bool,
    ) -> ConstraintLogger | None:
        """
        Prepare a constraint for this trajectory and return its logger.

        Constraints work on the model's timesteps (0 to num_timesteps - 1)
        whatever grid the sampler steps through, so they are always told the
        full number of training timesteps.

        Parameters
        ----------
        constraint : Constraint or None
            Constraint to guide sampling with, if any.
        sequence_length : int
            Number of residues.
        show_progress_bar : bool
            Whether per-step progress bars are wanted at all. The logger only
            shows its "Applying constraints" bar if this is True and the
            constraint was made with verbose=True.

        Returns
        -------
        ConstraintLogger or None
            A logger that has been set up, or None without a constraint.

        Raises
        ------
        ValueError
            If a constraint is given to a sampler that does not support them.
        """
        if constraint is None:
            return None

        if not self.supports_constraints:
            raise ValueError(f"{self.name} does not support constraints; use DDIM, PLMS or DDPM")

        constraint.initialize(
            self.encoder_model,
            self.latent_space_scaling_factor,
            self.num_timesteps,
            sequence_length,
        )
        logger = ConstraintLogger(n_steps=self.num_timesteps, verbose=show_progress_bar and constraint.verbose)
        logger.setup()
        return logger

    @torch.no_grad()
    @float32_matmul_precision(MODEL_FLOAT32_MATMUL_PRECISION)
    def sample(
        self,
        num_conformations: int,
        sequence: str,
        show_per_step_progress_bar: bool = True,
        batch_count: int = 1,
        max_batch_count: int = 1,
        constraint: Constraint | None = None,
    ) -> torch.Tensor:
        """
        Generate distance maps for one sequence.

        Parameters
        ----------
        num_conformations : int
            Number of conformations to generate in this batch.
        sequence : str
            Amino acid sequence to condition on.
        show_per_step_progress_bar : bool, optional
            Whether to show a progress bar over the denoising steps. Default True.
        batch_count : int, optional
            Number of this batch, shown in the progress bar. Default 1.
        max_batch_count : int, optional
            Total number of batches, shown in the progress bar. Default 1.
        constraint : Constraint or None, optional
            Constraint that guides the latents after every step, using the
            clean latents estimated during the step (see _guide()). Default
            None.

        Returns
        -------
        torch.Tensor
            Decoded, uncropped distance maps in Angstroms, shape
            (num_conformations, 1, 384, 384), on the model's device.

        Raises
        ------
        ValueError
            If num_conformations is not a positive integer, or a constraint is
            given to a sampler that does not support them.
        """
        check_conformation_count(num_conformations)
        guidance_logger = self._start_guidance(constraint, len(sequence), show_per_step_progress_bar)

        context, attention_mask = self.encode_sequence(sequence)
        latents = torch.randn((num_conformations, *LATENT_SHAPE), device=self.device, generator=self.generator)

        progress_bar_position = PER_STEP_PROGRESS_BAR_POSITION
        if guidance_logger is not None and guidance_logger.verbose:
            progress_bar_position = CONSTRAINT_PROGRESS_BAR_POSITION + 1

        progress_bar = tqdm(
            total=self.n_steps,
            disable=not show_per_step_progress_bar,
            position=progress_bar_position,
            leave=False,
            desc=f"{self.name} steps (batch {batch_count} of {max_batch_count})",
        )

        self._track_clean_estimate = constraint is not None
        self._clean_estimate = None

        history: list[torch.Tensor] = []
        for step_index, timestep in enumerate(self.timesteps):
            latents = self.denoising_step(latents, step_index, context, attention_mask, history)

            # guidance acts on the latents a step has produced, labelled by the
            # timestep the step started from; nothing is left to guide after
            # DDPM's step from timestep 0
            if constraint is not None and timestep != 0:
                latents = self._guide(constraint, latents, step_index, guidance_logger)

            progress_bar.update(1)

        # do not keep the last batch's clean estimate alive between calls
        self._track_clean_estimate = False
        self._clean_estimate = None

        progress_bar.close()
        if guidance_logger is not None:
            guidance_logger.close()

        return self.decode(latents)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Decode clean latents into distance maps, a few conformations at a time.

        Decoding is by far the most memory-hungry part of sampling, so it is
        done configs.VAE_DECODE_CHUNK_SIZE conformations at a time rather
        than for the whole batch at once. The VAE treats every conformation
        independently, so this does not change what is computed.

        Parameters
        ----------
        latents : torch.Tensor
            Clean latents in the diffusion model's scaled space, shape
            (batch, 1, 24, 24).

        Returns
        -------
        torch.Tensor
            Distance maps in Angstroms, shape (batch, 1, 384, 384).
        """
        # undo the scaling the diffusion model was trained on
        scaled_latents = latents / self.latent_space_scaling_factor

        decoded_chunks = []
        for chunk in torch.split(scaled_latents, configs.VAE_DECODE_CHUNK_SIZE):
            # copy each chunk out straight away: under torch.compile(mode=
            # "reduce-overhead") the decoder's output buffer is overwritten by
            # its next call
            decoded_chunks.append(self.encoder_model.decode(chunk).clone())
        return torch.cat(decoded_chunks)
