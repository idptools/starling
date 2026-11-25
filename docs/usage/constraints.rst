Guided Sampling with Constraints
================================

STARLING exposes hooks for steering the diffusion process with physics-inspired
constraints. Use this page when you need to encode experimental restraints or
bias ensembles toward specific structural properties.

Constraint overview
-------------------

All restraints live in :mod:`starling.inference.constraints` and derive from a
common :class:`~starling.inference.constraints.Constraint` base class. They can
be passed directly to :func:`starling.generate` through the ``constraint``
argument, either one at a time or as a list/tuple (see below). Constraints work
with the DDIM (default), PLMS and DDPM samplers; the DPM++ sampler does not
support them.

Residue indices are 0-based (the first residue is 0) and are checked against
the sequence length when sampling starts.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Class
     - Description
   * - :class:`~starling.inference.constraints.DistanceConstraint`
     - Maintain a target distance (Å) between two residues with optional
       tolerance and force constant control.
   * - :class:`~starling.inference.constraints.RgConstraint`
     - Bias ensembles toward a target radius of gyration.
   * - :class:`~starling.inference.constraints.ReConstraint`
     - Enforce an end-to-end distance between the first and last residues.
   * - :class:`~starling.inference.constraints.HelicityConstraint`
     - Turn a residue range into an α-helix: helix-sized in the distance maps,
       and a real right-handed helix in the 3D structures (see
       :ref:`helical-regions`). The range is ``resid_start`` to
       ``resid_end - 1`` (``resid_end`` is exclusive, like a Python slice).
   * - :class:`~starling.inference.constraints.BondConstraint`
     - Penalise deviations from ideal backbone bond lengths.
   * - :class:`~starling.inference.constraints.StericClashConstraint`
     - Discourage steric clashes by penalising distances below a threshold.
   * - :class:`~starling.inference.constraints.MultiConstraint`
     - Combine several constraints into a single guidance step.

Each individual constraint accepts ``force_constant`` (default ``2.0``) and,
except :class:`~starling.inference.constraints.StericClashConstraint`,
``tolerance`` (default ``0.0``), plus these shared keyword arguments:

``constraint_weight``
   Scalar applied to the gradient update (default ``1.0``). Guidance strength
   does not depend on the batch size: each conformation is moved by the
   gradient of its own loss, calibrated so that existing values behave as they
   did at the default batch size of 100. A step never goes past the
   constraint's target, so a large weight (or ``force_constant``) tightens a
   constraint rather than overshooting it.

``iterations``
   Gradient iterations per guided step (default ``1``, or ``4`` for
   :class:`~starling.inference.constraints.HelicityConstraint`). More
   iterations hold a constraint the model resists more tightly, and cost
   proportionally more.

``guidance_start`` / ``guidance_end``
   Normalised diffusion timestep window (``0`` is the start, ``1`` the end) in
   which the constraint is active.
   :class:`~starling.inference.constraints.HelicityConstraint` starts at
   ``0.5`` by default; everything else starts at ``0``.

``schedule``
   Strategy for time-dependent scaling. ``"cosine"`` (default) fades the
   influence in smoothly from zero at the start of sampling to full strength at
   the end; ``"bell_shaped"`` peaks about 43% of the way through sampling;
   ``"linear"`` ramps linearly from zero to full strength; pass ``None`` to
   keep a constant weight. Any other value raises a ``ValueError``.

``verbose``
   Log per-step statistics when ``True``.

Basic example
-------------

.. code-block:: python

   from starling import generate
   from starling.inference.constraints import DistanceConstraint, MultiConstraint, RgConstraint

   constraint = DistanceConstraint(
       resid1=15,
       resid2=42,
       target=35.0,
       tolerance=2.0,
       force_constant=3.0,
       guidance_start=0.2,
       guidance_end=0.8,
   )

   # Combine multiple restraints with a MultiConstraint (a plain list also
   # works and is wrapped in a MultiConstraint for you)
   constraints = MultiConstraint(
       [constraint, RgConstraint(target=25.0, force_constant=1.5)],
   )

   ensemble = generate(
       "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK",
       conformations=200,
       constraint=constraints,
       return_single_ensemble=True,
   )

Constraints receive the internal encoder and latent scaling factors
automatically, so no additional setup is required.

Passing a plain list or tuple of constraints to ``generate()`` also works: it is
wrapped in a :class:`~starling.inference.constraints.MultiConstraint` with the
default ``"cosine"`` schedule. Inside a ``MultiConstraint`` the losses of all
constraints are combined into one guidance step at each diffusion step. Each
constraint keeps its own ``constraint_weight`` and
``guidance_start``/``guidance_end`` window, but the time schedule is the
``MultiConstraint``'s, set with its own ``schedule`` argument (for example
``MultiConstraint([...], schedule="bell_shaped")``). The constraints' own
``schedule`` settings are ignored, with a warning for any that differ from the
``MultiConstraint``'s.

How guidance works
------------------

At every denoising step the sampler has an estimate of the clean latents: what
the current, still noisy, latents would denoise to. Guidance decodes that
estimate into distance maps, works out each conformation's loss, and nudges
the estimate down the loss gradient. The nudge is then carried into the noisy
latents, so the next step starts from somewhere that fits the constraint a
little better.

Two things keep this stable:

* a step is never longer than the Polyak step (loss / \|gradient\|²), so it
  can't jump past the target however stiff the constraint is;
* a step can't move a conformation's latents by more than 1.0 (L2 norm).

.. note::

   Earlier versions worked out the loss on the decoded *noisy* latents, which
   aren't distance maps of anything until the last few steps, and had no
   limit on overshooting. Guided ensembles made with the same seed therefore
   differ from earlier versions, and constraints are now met much more
   closely. On an 85-residue sequence with the default settings, an
   end-to-end target of 90 Å used to give 88.8 ± 12.0 Å (with bonds stretched
   to 4.3 Å) and now gives 90.7 ± 0.4 Å (bonds untouched); a radius of
   gyration target of 32 Å used to give 31.6 ± 0.9 Å and now gives
   32.09 ± 0.03 Å. If you want a spread around the target rather than every
   conformation sitting on it, lower ``force_constant`` (0.1 gave
   29.2 ± 2.2 Å for that Rg target) or set a ``tolerance``.

.. _helical-regions:

Helical regions
---------------

:class:`~starling.inference.constraints.HelicityConstraint` turns a stretch of
the sequence into an α-helix. It does this in two places, because STARLING's
distance maps can't hold the local geometry of a helix: the VAE that decodes
them was trained on simulations with no helices, and a true helix passed
through it comes back with residues *i* and *i*\ +3 about 7.4 Å apart instead
of 5.05 Å.

1. **In the distance maps**, guidance pulls every pair of residues in the
   region towards its distance in an ideal α-helix. The region ends up with
   the length and thickness of a helix, and the rest of the chain arranges
   itself around it. Distances between residues fewer than about five apart
   stay longer than a helix's.
2. **In the 3D structures**, the region is rebuilt as an ideal right-handed
   α-helix and held there while the structure is relaxed. This needs
   ``return_structures=True``.

.. code-block:: python

   from starling import generate
   from starling.inference.constraints import HelicityConstraint

   sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"

   # residues 30 to 49 (0-based; resid_end is exclusive) become a helix
   helix = HelicityConstraint(resid_start=30, resid_end=50)

   ensemble = generate(
       sequence,
       conformations=100,
       constraint=helix,
       return_structures=True,   # the helix itself is built in 3D
       return_single_ensemble=True,
   )

   # the structures hold the real helix...
   trajectory = ensemble.trajectory

   # ...and the maps hold a helix-sized segment
   maps = ensemble.distance_maps()

On this sequence the region's distances are within about 1.3 Å (RMSD) of an
ideal helix in the maps, against 5.8 Å without the constraint, and within
0.2 Å in the relaxed structures, where *i* to *i*\ +3 averages 5.1 Å. The
radius of gyration of the whole chain barely moves (25.6 to 25.2 Å).

A few things to know:

* Want two helices? Pass a list: ``constraint=[HelicityConstraint(5, 20),
  HelicityConstraint(40, 60)]``.
* Regions shorter than four residues (less than one turn) are guided but not
  built as helices in 3D, with a warning.
* The helix is only built by ``generate(return_structures=True)``. Structures
  made later from the maps alone (``Ensemble.build_ensemble_trajectory()``,
  ``starling2pdb``, ``starling2xtc``) don't know about the constraint and have
  no helix.
* With ``relax=False`` the helix is still built, but nothing then sorts out
  overlaps between the helix and the rest of the chain.
* Helicity guidance runs four gradient iterations per step over the second
  half of sampling, so it's about twice the cost of another constraint.
  ``iterations=1`` is faster and gets within about 1.9 Å in the maps; the 3D
  helix is the same either way.

To build or hold helices in structures you already have, use
:func:`starling.structure.helix.build_helices` and the ``helical_regions``
argument of :func:`starling.minimizer.relax_conformations
<starling.minimizer.relax.relax_conformations>`.

Tuning gradients
----------------

The base class exposes helpers that make it easier to keep guidance stable:

* ``constraint_weight`` – increase to tighten the restraint, decrease to allow
  more variation.
* ``iterations`` – increase when a constraint asks for something the model
  resists (as a helix does).
* ``get_time_scale`` – schedules with strong mid-to-late emphasis tend to
  stabilise final structures without derailing early denoising.
* ``get_adaptive_clip_threshold`` – advanced users can subclass and override to
  change gradient clipping behaviour.

See Also
--------

* :doc:`ensemble_generation` – Complete sampling options and batching guidance
* :doc:`ensemble` – Analyzing constrained ensembles once they are saved
* :doc:`performance` – Accelerating generation with PyTorch compilation
* :mod:`starling.inference.constraints` – Full API reference for constraint classes
