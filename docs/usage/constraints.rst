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
   * - :class:`~starling.inference.constraints.StructureConstraint`
     - **Experimental.** Hold part of the sequence in a folded structure read
       from a PDB file, and generate disordered tails, linkers and loops
       around it (see :ref:`folded-domains`).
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
   :class:`~starling.inference.constraints.HelicityConstraint` and
   :class:`~starling.inference.constraints.StructureConstraint`). More
   iterations hold a constraint the model resists more tightly, and cost
   proportionally more (see :ref:`constraint-cost`).

``guidance_start`` / ``guidance_end``
   Normalised diffusion timestep window (``0`` is the start, ``1`` the end) in
   which the constraint is active.
   :class:`~starling.inference.constraints.HelicityConstraint` starts at
   ``0.5`` by default; everything else starts at ``0``.

``fraction_of_conformers``
   Fraction of the conformations the constraint is applied to, from ``0`` to
   ``1`` (default ``1.0``, all of them). With ``0.2`` and 100 conformations,
   the first 20 are generated with the constraint and the other 80 without
   it (see :ref:`fraction-of-conformers`).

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

.. _constraint-cost:

What a constraint costs
-----------------------

Nearly all the extra time a constraint takes goes on **gradient evaluations**.
Each one decodes the clean estimate into distance maps through the VAE and
works back from the loss to its gradient. Working out the loss itself (a
radius of gyration, a distance) costs next to nothing by comparison. So what a
constraint costs comes down to how many gradient evaluations it runs:

    gradient evaluations = guided steps × iterations per step

With the default sampler (DDIM with ``steps=30``, which takes 31 denoising
steps), that's:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Constraint
     - Guided steps
     - Iterations per step
     - Gradient evaluations
   * - :class:`~starling.inference.constraints.DistanceConstraint`,
       :class:`~starling.inference.constraints.RgConstraint`,
       :class:`~starling.inference.constraints.ReConstraint`,
       :class:`~starling.inference.constraints.BondConstraint`,
       :class:`~starling.inference.constraints.StericClashConstraint`
     - 31
     - 1
     - 31
   * - :class:`~starling.inference.constraints.HelicityConstraint`
     - 16
     - 4
     - 64
   * - :class:`~starling.inference.constraints.StructureConstraint`
     - 31
     - 4
     - 124
   * - ``StructureConstraint`` with ``iterations=2, guidance_start=0.5``
     - 16
     - 2
     - 32

Why the numbers differ:

* **A size or a distance takes one iteration per step.** A chain with a
  particular radius of gyration, or two residues a particular distance apart,
  is something the diffusion model is happy to make, so one nudge per step is
  enough and the model carries it forward.
* **A helix or a folded domain takes four.** Neither is anything the model was
  trained on, so it takes most of a correction back out again at the next
  step. Several iterations per step are what it takes to get the region as
  close to the target as the distance maps can hold.
* **A helix is only guided for the second half of sampling.** A helix is local
  structure, which the model doesn't settle until then; starting half-way
  gives the same helices for half the cost.
* **A folded domain is guided from the start**, so that the disordered
  residues are denoised around something of the right size and shape all the
  way through. That makes it the most expensive constraint. If you only care
  about the 3D structures, ``iterations=2, guidance_start=0.5`` gives the same
  folded domain for about a quarter of the cost.

Constraints in a list share their gradient evaluations: the losses are added
up and differentiated together, and each step runs as many iterations as the
most demanding constraint that's active at that step asks for. So:

* adding an ``RgConstraint``, ``ReConstraint`` or ``DistanceConstraint`` to a
  ``StructureConstraint`` costs nothing extra (still 124);
* ``[RgConstraint, ReConstraint]`` costs the same as either alone (31);
* ``[RgConstraint, HelicityConstraint]`` runs one iteration per step for the
  first half and four for the second (15 + 64 = 79).

Two more things set the cost. The number of guided steps follows ``steps`` (50
steps means 50 guided steps, so 200 gradient evaluations for a
``StructureConstraint``), and PLMS takes the same number as DDIM. And each
gradient evaluation is done for a whole batch at once, so the time it takes
grows with the number of conformations in the batch. A constraint with
``fraction_of_conformers`` below 1 only guides that fraction of the
conformations, so it costs that fraction as much.

.. _fraction-of-conformers:

Constraining only some of the conformations
-------------------------------------------

Every constraint takes ``fraction_of_conformers``: the fraction of the
ensemble it's applied to. The default, ``1.0``, is every conformation.

.. code-block:: python

   from starling import generate
   from starling.inference.constraints import RgConstraint

   sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"

   # half of the conformations are held at a radius of gyration of 20 Å
   compact_half = RgConstraint(target=20.0, fraction_of_conformers=0.5)

   ensemble = generate(sequence, conformations=20, constraint=compact_half, return_single_ensemble=True)

   ensemble.radius_of_gyration()[:10]   # 20.0 to 20.1 Å, every one
   ensemble.radius_of_gyration()[10:]   # 16 to 37 Å: no constraint

How it works:

* **The constrained conformations come first.** ``generate()`` makes the first
  ``fraction_of_conformers × conformations`` conformations with the constraint
  and the rest without it, then hands back one ensemble. So in the example the
  constrained ones are ``[:10]``.
* **The count is exact, not sampled.** It's rounded to the nearest whole
  conformation (0.2 of 16 is 3). If that rounds a fraction above 0 down to no
  conformations, or one below 1 up to all of them, you get a warning.
* **Each part is made the way it needs.** A helix or a folded domain is built
  into the 3D structures of the conformations that have the constraint and
  not the others, and with ``remove_errors=True`` a discarded conformation is
  replaced by one with the same constraints, so the counts hold.
* **It only costs what it guides.** A constraint on 20% of the conformations
  takes 20% of the guidance.

.. _nested-fractions:

Several constraints with different fractions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a list, each constraint keeps its own fraction, and each is applied to the
*first* so-many conformations. That makes the constrained sets **nested**:
the conformations that have the constraint with the smallest fraction also
have every constraint with a larger one.

.. code-block:: python

   from starling.inference.constraints import HelicityConstraint, ReConstraint, RgConstraint

   constraints = [
       HelicityConstraint(resid_start=30, resid_end=50, fraction_of_conformers=0.6),
       RgConstraint(target=20.0, fraction_of_conformers=0.5),
       ReConstraint(target=50.0, fraction_of_conformers=0.3),
   ]

   ensemble = generate(
       sequence,
       conformations=100,
       constraint=constraints,
       return_structures=True,
       return_single_ensemble=True,
   )

With 100 conformations, the ensemble comes out as four consecutive blocks:

.. list-table::
   :header-rows: 1
   :widths: 25 20 15 15 15

   * - Conformations
     - How many
     - Helix (0.6)
     - Rg (0.5)
     - Re (0.3)
   * - 0 to 29
     - 30
     - yes
     - yes
     - yes
   * - 30 to 49
     - 20
     - yes
     - yes
     - \-
   * - 50 to 59
     - 10
     - yes
     - \-
     - \-
   * - 60 to 99
     - 40
     - \-
     - \-
     - \-

Here's how that's built:

1. Each fraction is turned into a count from the start of the ensemble: the
   helix covers the first 60 conformations, the Rg target the first 50, and
   the Re target the first 30.
2. Those counts are where the blocks begin and end (30, 50 and 60). A
   constraint applies to a block if its count reaches past where the block
   starts.
3. ``generate()`` makes each block as an ensemble of its own, with just that
   block's constraints, and joins the blocks in order.

And what it means:

* **Each constraint gets exactly its own fraction.** 60 conformations have the
  helix, 50 the Rg target and 30 the Re target.
* **The overlaps are as large as they can be.** Every conformation with the Re
  target also has the Rg target and the helix, and every one with the Rg
  target has the helix. Nothing has the Rg target without the helix.
* **That's not the same as picking conformations independently.** If each
  constraint chose its conformations at random, about 30 would have the helix
  and the Rg target together (0.6 × 0.5) and about 9 would have all three.
  Here it's 50 and 30.
* **Constraints that share conformations have to be compatible.** The first
  30 conformations are asked for the helix, the Rg and the Re all at once, so
  those targets need to be reachable together.
* **The order of the list doesn't matter**, only the fractions. Two
  constraints with the same fraction share exactly the same conformations.
* **Each count is rounded separately.** With 10 conformations the blocks are
  3, 2, 1 and 4.
* **Each block is guided, built and relaxed for what it has.** In the example
  the helix is built into the 3D structures of conformations 0 to 59 only,
  and conformations 60 to 99 aren't guided at all. Every block uses the list's
  schedule, as a list holding just that block's constraints would.

Pass ``verbose=True`` to ``generate()`` and it prints which conformations get
which constraints:

.. code-block:: text

   Constraints by conformer:
     conformers 0 to 29: HelicityConstraint, RgConstraint, ReConstraint
     conformers 30 to 49: HelicityConstraint, RgConstraint
     conformers 50 to 59: HelicityConstraint
     conformers 60 to 99: no constraint

Constraints on different conformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you want two constraints on *different* conformations (one helix in 20% of
the ensemble and another helix in a different 20%, say), generate the parts
separately and join them yourself:

.. code-block:: python

   import numpy as np
   from soursop.sstrajectory import SSTrajectory

   from starling.structure.coordinates import create_ca_topology_from_coords
   from starling.structure.ensemble import Ensemble

   settings = dict(return_structures=True, return_single_ensemble=True, remove_errors=True)

   # different seeds, or the parts start from the same noise
   first_helix = generate(sequence, conformations=20, constraint=HelicityConstraint(30, 50), seed=1, **settings)
   second_helix = generate(sequence, conformations=20, constraint=HelicityConstraint(60, 75), seed=2, **settings)
   no_helix = generate(sequence, conformations=60, seed=3, **settings)
   parts = [first_helix, second_helix, no_helix]

   # join the distance maps and the coordinates, in that order
   distance_maps = np.concatenate([part.distance_maps() for part in parts])
   coordinates_nm = np.concatenate([part.trajectory.traj.xyz for part in parts])
   trajectory = SSTrajectory(TRJ=create_ca_topology_from_coords(sequence, coordinates_nm)).proteinTrajectoryList[0]
   ensemble = Ensemble(distance_maps, sequence, ssprot_ensemble=trajectory)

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
* The constraint makes the region a helix in *every* conformation. For a
  helix that's only there some of the time, see :ref:`partly-populated-helices`.

.. _partly-populated-helices:

A helix in only some of the conformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lots of disordered regions have a helix that's there 10 or 20% of the time.
Say how often with ``fraction_of_conformers`` (see
:ref:`fraction-of-conformers`). For a helix in 20% of 100 conformations:

.. code-block:: python

   from starling import generate
   from starling.inference.constraints import HelicityConstraint

   sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"

   # residues 30 to 49 are a helix in 20% of the conformations
   helix = HelicityConstraint(resid_start=30, resid_end=50, fraction_of_conformers=0.2)

   ensemble = generate(
       sequence,
       conformations=100,
       constraint=helix,
       return_structures=True,   # the helix itself is built in 3D
       return_single_ensemble=True,
   )

   # one ensemble of 100 conformations; the first 20 have the helix
   helical_part = ensemble.trajectory.traj[:20]

   ensemble.save("partly_helical")              # partly_helical.starling
   ensemble.save_trajectory("partly_helical")   # partly_helical.pdb and .xtc

``generate()`` makes the first 20 conformations with the constraint and the
other 80 without it. On this sequence, residues *i* and *i*\ +3 of the region
are 5.1 Å apart on average in each of the first 20 conformations (a helix) and
9.1 Å apart in the other 80, none of which is below 8.3 Å.

A few things to know:

* It's all or nothing in each conformation: the whole region is a helix or
  none of it is. For a helix that's longer in some conformations than others,
  give a list. Fractions in a list are nested (see :ref:`nested-fractions`), so
  here the first 20% of the
  conformations have the long helix (the two regions overlap and are built as
  one), the next 30% have only its middle, and the rest have none:

  .. code-block:: python

     constraints = [
         HelicityConstraint(resid_start=30, resid_end=50, fraction_of_conformers=0.2),
         HelicityConstraint(resid_start=34, resid_end=46, fraction_of_conformers=0.5),
     ]

* If all you want are averages, you can also generate a fully helical and a
  fully disordered ensemble at whatever size you like and weight them, e.g.
  ``0.2 * with_helix.radius_of_gyration(return_mean=True) + 0.8 *
  without_helix.radius_of_gyration(return_mean=True)``.
* The real helix is in the 3D structures, not the distance maps (see above),
  so measure helicity on ``ensemble.trajectory``.

``demos/helix_constraint/helix_demo.py`` in the repository makes ensembles of
the TDP-43 low-complexity domain with its conserved-region helix (residues
321-340) at 20%, 50% and 100%, measures the helical fraction that comes out
(0.200, 0.499 and 0.999), saves the ensembles and draws the comparison. It
joins the two parts by hand, which is what ``fraction_of_conformers`` now does
for you.

To build or hold helices in structures you already have, use
:func:`starling.structure.helix.build_helices` and the ``helical_regions``
argument of :func:`starling.minimizer.relax_conformations
<starling.minimizer.relax.relax_conformations>`.

.. _folded-domains:

Folded domains from a PDB structure (experimental)
--------------------------------------------------

.. warning::

   **This is experimental.** The folded domain is held just as it is in the
   PDB file, but how the disordered regions interact with it hasn't been
   validated. STARLING was trained on disordered proteins alone, so
   attraction between a disordered region and a folded domain is likely
   under-represented. Check an ensemble against something you trust before
   relying on it, and expect the way this is called to change.

:class:`~starling.inference.constraints.StructureConstraint` lets you hand
STARLING a folded structure and have it generate the disordered parts around
it: tails at either end, linkers between domains, and loops inside one. You
give it a PDB file and say what to add; it works out the full sequence, and
you pass that sequence and the constraint to :func:`starling.generate`.

.. code-block:: python

   from starling import generate
   from starling.inference.constraints import StructureConstraint

   # ubiquitin (PDB 1UBQ) with a disordered tail at each end
   constraint = StructureConstraint.from_pdb(
       "1ubq.pdb",
       n_terminal="MSDNGSEQKPSGRDEGSSPKTEESGSGNQAPS",
       c_terminal="GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG",
   )

   # the full sequence: tail + ubiquitin + tail
   sequence = constraint.sequence

   ensemble = generate(
       sequence,
       conformations=100,
       constraint=constraint,
       return_structures=True,   # the folded domain itself is built in 3D
       return_single_ensemble=True,
   )

   # ubiquitin is the same in every conformation; the tails are an ensemble
   trajectory = ensemble.trajectory

Only the C-alpha atoms of the PDB file are used (STARLING works with one bead
per residue), and only its first model.

Like :class:`~starling.inference.constraints.HelicityConstraint`, this works in
two places, because STARLING's distance maps can only hold a folded domain
approximately (real ubiquitin passed through the VAE comes back 1.5 Å, RMSD,
from itself):

1. **In the distance maps**, guidance pulls every pair of residues in the
   domain towards its distance in the PDB structure. The disordered residues
   are denoised around a domain of about the right size and shape, so they
   feel it's there.
2. **In the 3D structures**, the exact PDB distances are written into the maps
   before they're turned into coordinates, the PDB coordinates are
   superimposed on the domain, and the domain is held rigid while the
   disordered residues relax around it. This needs ``return_structures=True``.

For the example above (100 conformations), ubiquitin's distances are within
2.7 Å (RMSD) of the crystal structure's in the maps, against 27 Å without the
constraint, and its C-alpha atoms are within 0.24 Å (RMSD) of the crystal
structure in the relaxed structures. Bond lengths are 3.82 ± 0.16 Å, as
without the constraint, and no tail residue comes closer than 4.3 Å to the
domain. ``demos/structure_constraint/structure_demo.py`` in the repository runs
this example, with and without the constraint, and draws the comparison.

More examples
~~~~~~~~~~~~~

Each of these makes a constraint; you then generate with it just as above:

.. code-block:: python

   ensemble = generate(
       constraint.sequence,
       conformations=100,
       constraint=constraint,
       return_structures=True,
       return_single_ensemble=True,
   )

Residues are referred to by their numbers in the PDB file.

**A tail at one end only.** Leave out the one you don't want.

.. code-block:: python

   constraint = StructureConstraint.from_pdb(
       "1ubq.pdb",
       c_terminal="GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG",
   )

**A disordered loop inside a domain.** ``loops`` takes the PDB number of the
residue the loop comes after. This is also how you fill in residues that are
missing from a structure.

.. code-block:: python

   # 23 disordered residues between residues 9 and 10 of ubiquitin
   constraint = StructureConstraint.from_pdb("1ubq.pdb", loops={9: "GSGSEGKPSDGSRNQESGAPTSG"})

   # which residues ended up where
   template = constraint.template
   template.disordered_regions()   # [(9, 32)]: 0-based, end exclusive
   template.index_of(10)           # 32: where PDB residue 10 sits in the sequence

**Two domains with a disordered linker between them.** ``domains`` holds each
range rigid on its own, so the domains can move relative to one another, and
treats everything else in the file as disordered (with its own sequence).

.. code-block:: python

   # T4 lysozyme (PDB 2LZM): residues 1-59 and 81-164 are each held rigid,
   # and residues 60-80 become a disordered linker
   constraint = StructureConstraint.from_pdb("2lzm.pdb", domains=[(1, 59), (81, 164)])

   constraint.template.disordered_regions()   # [(59, 80)]

**With other constraints.** Put them in a list. Other constraints use 0-based
positions in the full sequence, so work those out from the tail lengths (or
with ``template.index_of()``).

.. code-block:: python

   from starling.inference.constraints import HelicityConstraint, RgConstraint

   c_terminal = "GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG"
   structure = StructureConstraint.from_pdb("1ubq.pdb", c_terminal=c_terminal)
   sequence = structure.sequence

   # a helix in the tail: its 11th to 30th residues
   tail_start = len(sequence) - len(c_terminal)   # 76
   helix = HelicityConstraint(resid_start=tail_start + 10, resid_end=tail_start + 30)

   ensemble = generate(
       sequence,
       conformations=100,
       constraint=[structure, helix],
       return_structures=True,
       return_single_ensemble=True,
   )

   # or a target radius of gyration (in Å) for the whole chain
   ensemble = generate(
       sequence,
       conformations=100,
       constraint=[structure, RgConstraint(target=20.0)],
       return_structures=True,
       return_single_ensemble=True,
   )

**A quicker run.** Guidance is what takes the time. Two iterations over the
second half of sampling need a quarter of it and give the same folded domain
in the 3D structures (the distance maps end up about 1 Å further from it).
``relax="fast"`` shortens the relaxation, and ``remove_errors=True`` replaces
the odd conformation with a tail caught against the domain.

.. code-block:: python

   constraint = StructureConstraint.from_pdb(
       "1ubq.pdb",
       n_terminal="MSDNGSEQKPSGRDEGSSPKTEESGSGNQAPS",
       c_terminal="GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG",
       iterations=2,
       guidance_start=0.5,
   )

   ensemble = generate(
       constraint.sequence,
       conformations=100,
       constraint=constraint,
       return_structures=True,
       return_single_ensemble=True,
       relax="fast",
       remove_errors=True,
   )

**A template you build yourself.** ``from_pdb`` covers one chain of one file.
For anything else (two copies of a domain, domains from different files,
coordinates from a prediction), put the sequence together yourself and say
which residues have known coordinates with one
:class:`~starling.structure.rigid_groups.RigidGroup` per domain. Coordinates
are C-alpha positions in Å.

.. code-block:: python

   import numpy as np

   from starling.structure.rigid_groups import RigidGroup
   from starling.structure.template import StructureTemplate, structure_template_from_pdb

   # ubiquitin's sequence and C-alpha coordinates, read from the PDB file
   ubiquitin = structure_template_from_pdb("1ubq.pdb")
   domain_sequence = ubiquitin.sequence
   domain_coordinates = ubiquitin.rigid_groups[0].coordinates   # shape (76, 3), in Å

   # two ubiquitins joined by a disordered linker
   linker = "GSGSEGKPSDGSRNQESGAPTSGSGS"
   sequence = domain_sequence + linker + domain_sequence
   n_domain = len(domain_sequence)
   second_start = n_domain + len(linker)

   template = StructureTemplate(
       sequence,
       (
           RigidGroup(indices=np.arange(0, n_domain), coordinates=domain_coordinates),
           RigidGroup(indices=np.arange(second_start, second_start + n_domain), coordinates=domain_coordinates),
       ),
   )
   constraint = StructureConstraint(template)

Things to know
~~~~~~~~~~~~~~

* By default the whole chain is one rigid body. Give ``domains`` to hold each
  domain rigid on its own; anything in the PDB file outside every domain is
  then treated as disordered.
* If the structure has residues missing (a gap of more than 4.6 Å between
  consecutive C-alpha atoms), you have to give their sequence with ``loops``;
  you'll get an error saying where.
* If the PDB file has more than one protein chain, say which with ``chain="A"``.
* Non-standard residues (selenomethionine, say) aren't accepted; swap them for
  standard ones first.
* The constraint only works with its own sequence. Passing any other sequence
  to ``generate()`` raises an error.
* The full sequence can't be longer than STARLING's limit of 380 residues.
* The exact domain is only built by ``generate(return_structures=True)``. The
  distance maps (``ensemble.distance_maps()``), and structures made later from
  them alone (``Ensemble.build_ensemble_trajectory()``, ``starling2pdb``,
  ``starling2xtc``), hold it to 3 Å or so.
* With ``relax=False`` the domain is still built, but the bonds joining it to
  the disordered residues are left several Angstroms too long (you'll get a
  warning). Relaxation is what closes the chain up.
* During relaxation a disordered region keeps the shape STARLING gave it, but
  where it sits relative to the domain is allowed to shift (by about 3 Å on
  average) so that the chain closes and nothing overlaps the domain.
* Now and then a tail gets caught against the domain where the two join,
  which leaves a bond or two about 6 Å long: 1 conformation in 100 in the
  example above. ``remove_errors=True`` spots these and replaces them.
* It's the most expensive constraint: four gradient iterations at every
  step (see :ref:`constraint-cost`). The example above took about five
  minutes on an M-series Mac, against 13 seconds without the constraint.
  ``iterations=2, guidance_start=0.5`` needs a quarter of the guidance and
  gives the same structures for the folded domain, with maps about 1 Å
  further from it.
* It combines with other constraints in a list, e.g. a
  :class:`~starling.inference.constraints.HelicityConstraint` in one of the
  tails.

To put domains into structures you already have, use
:func:`starling.structure.rigid_groups.build_rigid_groups` and the
``rigid_groups`` argument of :func:`starling.minimizer.relax_conformations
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
