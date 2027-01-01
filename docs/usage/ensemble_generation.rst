Ensemble Generation
====================

STARLING provides powerful tools for generating conformational ensembles of intrinsically disordered proteins (IDPs). This guide covers everything from basic usage to advanced options.

.. seealso::

     * :doc:`cli` for command-line generation and conversion helpers.
     * :doc:`constraints` to steer sampling with experimental restraints.
     * :doc:`performance` to enable Torch compilation.

Getting Started
----------------

When to Use STARLING
~~~~~~~~~~~~~~~~~~~~

STARLING is designed for:

* Generating structural ensembles of intrinsically disordered proteins (IDPs)
* Predicting conformational properties of disordered regions
* Exploring the conformational space of proteins with significant disorder

.. _use-the-structures:

Which output to use: the 3D structures
--------------------------------------

.. important::

   **From STARLING 3.0.0, treat the 3D structures as the ensemble.** STARLING
   now makes them by default (``return_structures=True`` in Python, and no
   flag needed on the command line), so do your analysis on them. In earlier
   versions the distance maps were the
   output to trust, because the structures rebuilt from them had compressed
   bonds and overlapping beads. That's no longer true: the structures are now
   refined as they're built, and they're the more accurate of the two.

STARLING's model predicts a distance map for each conformation, and the 3D
structure is built from that map. Building it used to be a plain conversion.
It's now a refinement, for three reasons:

* **A structure is a real 3D object, and a distance map needn't be.** Every
  distance in a map is predicted with its own small error, so the distances in
  one map don't quite agree with each other, and no set of 3D coordinates
  reproduces all of them at once. Reconstruction finds the coordinates that
  fit the map best, leaning hardest on the distances STARLING predicts most
  accurately.
* **The structures are relaxed with Mpipi-GG**, the force field behind the
  simulations STARLING was trained on, while held to their distance map (see
  :ref:`relaxing-structures`). Bond lengths, bond angles, dihedrals and
  closest contacts end up close to those of Mpipi-GG simulations.
* **Helices and folded domains exist only in the structures.** A
  ``HelicityConstraint`` or ``StructureConstraint`` steers the distance maps
  towards the right shape, but the helix or domain itself is built in 3D (see
  :doc:`constraints`).

The global shape doesn't change: in our tests the average radius of gyration
and end-to-end distance from the structures and from the maps differ by less
than 1%. What you gain is everything that depends on where the beads actually
are.

.. code-block:: python

    from starling import generate

    sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"
    # 3D structures are made by default (return_structures=True)
    ensemble = generate(sequence, conformations=100, return_single_ensemble=True)

    # the refined structures, as a SOURSOP SSProtein with one frame per conformation
    structures = ensemble.trajectory

    # one value per conformation, in Angstroms
    rg = structures.get_radius_of_gyration()
    end_to_end = structures.get_end_to_end_distance()

    # distance between residues 10 and 50 (0-based) in every conformation, in Angstroms
    r_10_50 = structures.get_inter_residue_COM_distance(10, 50)

    # the coordinates themselves, for anything else: (conformations, residues, 3).
    # mdtraj holds them in nanometres, so multiply by 10 for Angstroms
    coordinates = structures.traj.xyz * 10

    # the .starling file keeps the structures, and save_trajectory() writes PDB + XTC
    ensemble.save("my_ensemble")
    ensemble.save_trajectory("my_ensemble")

Three things to know:

* **The analysis methods on** ``Ensemble`` **read the distance maps, not the
  structures.** ``radius_of_gyration()``, ``end_to_end_distance()``,
  ``rij()``, ``local_radius_of_gyration()``, ``hydrodynamic_radius()``,
  ``distance_maps()`` and ``contact_map()`` all work from the maps, whether or
  not the ensemble has structures. To analyse the structures, go through
  ``ensemble.trajectory`` as above (see the
  `SOURSOP documentation <https://soursop.readthedocs.io/>`_ for everything an
  ``SSProtein`` can do).
* **Only structures made during generation are refined.** If you generate
  with ``return_structures=False`` (``--no-structures``) and build structures
  afterwards (with
  ``ensemble.trajectory``, ``build_ensemble_trajectory()``, ``starling2xtc`` or
  ``starling2pdb``), they aren't relaxed, and they don't get the helices or
  folded domains a constraint asked for. You can relax them afterwards (see
  :ref:`relaxing-existing-ensembles`), but it's simpler to keep the default.
* **The maps are still fine for global dimensions.** If all you want is the
  radius of gyration or end-to-end distance of a lot of sequences, the maps
  give the same answer, and ``return_structures=False`` (``--no-structures``)
  skips the time it takes to build structures.

.. _matching-2-0-2:

Getting STARLING 2.0.2 behaviour
--------------------------------

STARLING 3.0.0 does more by default than 2.0.2 did. If you've got a pipeline
built around 2.0.2, or you're comparing against ensembles you made with it,
here's how to get the same kind of output from 3.0.0.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - What 2.0.2 gave you
     - Python, in 3.0.0
     - Command line, in 3.0.0
   * - Distance maps only (the 2.0.2 default)
     - ``generate(seq, return_structures=False)``
     - ``starling <seq> --no-structures``
   * - Structures built from the maps, with no force field (2.0.2's ``-r`` /
       ``return_structures=True``)
     - ``generate(seq, relax=False)``
     - ``starling <seq> --no-relax``

**Distance maps only.** This is what 2.0.2 made unless you asked for more.
Switch the structures off:

.. code-block:: python

    from starling import generate

    sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"

    # in 2.0.2 this was generate(sequence, return_single_ensemble=True)
    ensemble = generate(sequence, return_structures=False, return_single_ensemble=True)

    # the analysis methods read the maps, just as they did in 2.0.2
    rg = ensemble.radius_of_gyration()
    end_to_end = ensemble.end_to_end_distance()
    distance_maps = ensemble.distance_maps()

.. code-block:: bash

    # in 2.0.2 this was: starling <sequence> -c 400
    starling <sequence> -c 400 --no-structures

It's the same models (the weights haven't changed since 2.0.0) and the same
sampling defaults (DDIM, 30 steps, 400 conformations, 150 mM), and it takes
about as long as 2.0.2 did, since no structures are built.

**Structures with no force field.** 2.0.2 built structures only when you asked
(``-r`` or ``return_structures=True``), and it didn't relax them. Switch the
relaxation off:

.. code-block:: python

    # in 2.0.2 this was generate(sequence, return_structures=True, return_single_ensemble=True)
    ensemble = generate(sequence, relax=False, return_single_ensemble=True)

    # the raw reconstructed structures
    structures = ensemble.trajectory

.. code-block:: bash

    # in 2.0.2 this was: starling <sequence> -r
    starling <sequence> --no-relax

``-r`` is still accepted, so a 2.0.2 command with ``-r`` in it only needs
``--no-relax`` added.

**What you can't get back.** A few things changed for good, so 3.0.0 gives the
same kind of ensemble as 2.0.2 without being number-for-number identical:

* **The same seed gives different conformations.** 2.0.2 ran its models in
  training mode by mistake, which hid the ionic strength from the model at
  random about a fifth of the time. That's fixed, so individual maps differ.
  The ensembles agree: in six tests (five sequences of 60-140 residues, at
  150 mM or 20 mM, with 400 conformations each) the mean radius of gyration
  from 3.0.0 was within 2% of 2.0.2's and the mean end-to-end distance within
  3%, which is the sampling noise you'd expect from 400 conformations.
* **Unrelaxed structures are built by a better method.** 2.0.2's
  reconstruction has been removed, and ``relax=False`` gives the new weighted
  reconstruction without the force field. That's a good thing: in 2.0.2's
  structures about a third of the bonds were shorter than 3 Å (3.2 ± 0.5 Å on
  average) and the odd one was broken (up to 27 Å), where ``relax=False`` now
  gives 3.5-3.6 ± 0.15 Å with none broken, and the default relaxed structures
  give 3.8 ± 0.2 Å.
* ``num_cpus_mds`` **and** ``num_mds_init`` **are gone** (``--num-cpus`` and
  ``--num-mds-init`` on the command line). They tuned the old reconstruction.
  Delete them from your calls; leaving them in gives a ``TypeError`` in Python
  and an ``unrecognized arguments`` error on the command line.
* **Kirkwood-Riseman hydrodynamic radii are larger.** The formula was
  corrected, which raises ``hydrodynamic_radius(mode="kr")`` by a factor of
  N/(N-1) for a chain of N residues. The default (Nygaard) mode is unchanged
  (see :doc:`ensemble`).
* **Constrained ensembles sit much closer to their targets**, because
  constraint guidance was reworked (see :doc:`constraints`).
* **DDIM and PLMS with unusual step counts** use corrected timestep grids. The
  default of 30 steps, and 100 steps, use the same grids as before.

**If you need 2.0.2 exactly**, say to reproduce numbers you've already
published, install that version in an environment of its own (it uses the
same model weights as 3.0.0):

.. code-block:: bash

    conda create -n starling-2.0.2 python=3.11 -y
    conda activate starling-2.0.2
    # 2.0.2's starling command needs psutil, which it didn't install for you
    pip install idptools-starling==2.0.2 psutil

Basic Ensemble Generation
--------------------------

Command Line Interface
~~~~~~~~~~~~~~~~~~~~~~

The simplest way to generate an ensemble is using the command-line interface:

.. code-block:: bash

    starling MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK -c 100 --outname example_ensemble

Common Parameters:

* ``-c``: Number of conformations to generate (default: 400)
* ``--outname``: Base name for output files
* ``--ionic_strength``: Ionic strength in mM (default: 150)
* ``-s``/``--steps``: Number of diffusion steps (default: 30)
* ``--sampler``: Sampling algorithm to use (default: "ddim")
* ``--no-structures``: Skip the 3D structures. By default 3D structures
  (PDB + XTC) are written too, relaxed with Mpipi-GG unless ``--no-relax`` is
  given (see :ref:`relaxing-structures`; ``--relax full`` selects the slower,
  full relaxation mode). ``-r``, which used to switch them on, is still accepted

For a complete list of options, run:

.. code-block:: bash

    starling --help

Python API
~~~~~~~~~~

You can also generate ensembles programmatically:

.. code-block:: python

    from starling import generate
    
    # Basic usage with a single sequence
    sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"
    ensemble = generate(sequence, conformations=100, return_single_ensemble=True)
    ensemble.save("example_ensemble.starling")
    
    # Process multiple sequences at once; generate() returns a dict of
    # {name: Ensemble} unless return_single_ensemble=True
    sequences = [
        "GSGSGSGSGSGS",
        "ACDEFGHIKLMNPQRSTVWY"
    ]
    ensembles = generate(sequences, conformations=50)
    
    # Access individual ensembles from the returned dictionary
    for name, ens in ensembles.items():
        print(f"Ensemble {name}: {len(ens)} conformations")
        ens.save(f"{name}_ensemble.starling")

Working with Multiple Input Formats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

STARLING accepts various input formats:

.. code-block:: python

    # From a dictionary with custom names
    sequence_dict = {
        "protein_A": "GSGSGSGSGSGS",
        "protein_B": "ACDEFGHIKLMNPQRSTVWY"
    }
    ensembles = generate(sequence_dict, conformations=50)
    
    # From a FASTA file
    ensembles = generate("path/to/sequences.fasta", conformations=50)
    
    # From a TSV file (name, sequence format)
    ensembles = generate("path/to/sequences.tsv", conformations=50)

Tuples of sequences and ``pathlib.Path`` file paths work too. Non-canonical
residues raise a ``ValueError``, except in FASTA files, where they are converted
(X→G, B→N, U→C, Z→Q; ``*``, ``-`` and spaces removed) with a warning naming each
sequence that changed. Empty sequences are rejected, blank lines in TSV files
are skipped, and sequences longer than 380 residues are skipped with a warning
(if none are left, ``generate()`` raises a ``ValueError`` before loading the
models).

Environment Control
--------------------

Ionic Strength Control
~~~~~~~~~~~~~~~~~~~~~~

STARLING is trained on ensembles generated at three different ionic strengths (20mM, 150mM, 300mM).
You can adjust the ionic strength (any finite value >= 0 mM is accepted) to model different environments:

Command Line Interface:

.. code-block:: bash

    starling SEQUENCE -c 100 --ionic_strength 20 --outname low_ionic_strength_ensemble

Python API:

.. code-block:: python

    # Generate at physiological ionic strength (150mM)
    ensemble = generate(sequence, conformations=100, ionic_strength=150, return_single_ensemble=True)

    # Generate at low ionic strength (20mM)
    ensemble = generate(sequence, conformations=100, ionic_strength=20, return_single_ensemble=True)

    # Generate at high ionic strength (300mM)
    ensemble = generate(sequence, conformations=100, ionic_strength=300, return_single_ensemble=True)
    
    # Calculate and compare properties at different ionic strengths
    rg_150 = ensemble.radius_of_gyration(return_mean=True)
    print(f"Mean Rg at 150mM: {rg_150:.2f} Å")

Controlling Ensemble Size
~~~~~~~~~~~~~~~~~~~~~~~~~~

Balance quality and performance by adjusting ensemble size:

.. code-block:: python

    # Small ensemble for quick analysis
    small_ensemble = generate(sequence, conformations=20, return_single_ensemble=True)
    
    # Medium ensemble for standard analysis
    medium_ensemble = generate(sequence, conformations=100, return_single_ensemble=True)
    
    # Large ensemble for detailed statistical analysis
    large_ensemble = generate(sequence, conformations=500, return_single_ensemble=True)

Performance Tuning
------------------

Batch and Device Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Balance throughput and memory use by adjusting hardware-related options:

.. code-block:: python

    ensembles = generate(
        sequences,
        conformations=100,
        device="cuda:0",         # Pin generation to a specific accelerator
        batch_size=64,           # Increase to improve GPU utilisation
        show_progress_bar=True,
        verbose=False,
    )

``batch_size`` is capped at ``conformations``, and larger values increase peak
memory usage. For CPU-only runs, reduce ``batch_size`` or switch
``device`` to ``"cpu"`` for predictable performance.

Sampler Selection
~~~~~~~~~~~~~~~~~

STARLING supports multiple diffusion samplers so you can trade accuracy for
latency:

.. code-block:: python

    # Deterministic DDIM sampling – faster, deterministic trajectories
    ddim_ensemble = generate(sequence, conformations=100, sampler="ddim", steps=20, return_single_ensemble=True)

    # Pseudo linear multi-step (PLMS) sampling
    plms_ensemble = generate(sequence, conformations=100, sampler="plms", return_single_ensemble=True)

    # Second-order DPM-Solver++: fewer model evaluations
    dpmpp_ensemble = generate(sequence, conformations=100, sampler="dpmpp", steps=12, return_single_ensemble=True)

    # Stochastic DDPM reference: always uses the full training schedule
    ddpm_ensemble = generate(sequence, conformations=100, sampler="ddpm", return_single_ensemble=True)

DDIM-30 remains the default. DPM++ uses the existing model weights and decoder;
it does not support constraints (DDIM, PLMS and DDPM do). DDPM ignores
``steps`` and always uses all 1000 training timesteps. The deterministic
solvers still draw random initial noise.

PLMS needs at least 20 steps: ``generate(sampler="plms", steps=...)`` with fewer
raises a ``ValueError`` before any models are loaded (use DDIM or DPM++ for
fewer steps). DDIM issues a ``UserWarning`` below 10 steps, because such large
deterministic steps pull samples towards their mean and narrow the ensemble.

For reproducible ensembles, pass ``seed`` (``--seed`` on the command line) and
keep the device, batch size and other settings the same. A seeded call leaves
PyTorch's global random state untouched. Without a seed, sampling draws from
PyTorch's global generator, so seeding PyTorch before the call also works:

.. code-block:: python

    ensemble = generate(sequence, conformations=100, seed=42, return_single_ensemble=True)

    # or, equivalently for reproducibility
    import torch

    torch.manual_seed(42)
    ensemble = generate(sequence, conformations=100, return_single_ensemble=True)

Either way, relaxation draws its own random numbers, so changing ``relax`` or
``return_structures`` never changes the distance maps. SMACOF
reconstruction always runs at full float32 precision, whatever
``torch.set_float32_matmul_precision()`` is set to, so structures rebuilt from
saved distance maps are the same in any process.

DDIM preserves its legacy strided schedule: requesting 30 steps performs 31
model evaluations. Unsafe near-zero-SNR timesteps are capped and duplicates
removed. With few steps, where the strided grid would start well short of
pure noise (for example 10 steps, which would start at timestep 901), the
DDIM grid is instead stretched to start at the noisiest safe timestep; the
default 30 steps (and 100 steps) are unchanged. DPM++ uses rounded log-SNR
spacing; it warns if integer timestep collisions reduce the requested number
of evaluations.

A comparative validation runner for the samplers
(``devtools/scripts/validate_samplers.py``, which compares them against cached
DDPM reference ensembles) is not yet in the repository.

Model Compilation
~~~~~~~~~~~~~~~~~

For repeated predictions, compile the underlying PyTorch models once per
process:

.. code-block:: python

    import starling

    starling.set_compilation_options(enabled=True, mode="reduce-overhead")
    ensemble = generate(sequence, conformations=100)

The first invocation warms up kernels; subsequent calls reuse compiled graphs
and can reduce runtime by ~40% on supported GPUs. See :doc:`performance`
for advanced compilation options.

Guided Sampling
---------------

Constraint-driven Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~

STARLING can enforce experimental restraints during diffusion. Pass any
constraint (or list of constraints, which is combined into a
:class:`~starling.inference.constraints.MultiConstraint`) from
:mod:`starling.inference.constraints` to the ``constraint`` argument:

.. code-block:: python

    from starling.inference.constraints import DistanceConstraint

    # residue indices are 0-based and must lie within the sequence
    constraint = DistanceConstraint(
        resid1=10,
        resid2=60,
        target=50.0,
        tolerance=2.0,
        force_constant=2.5,
    )
    ensemble = generate(sequence, conformations=200, constraint=constraint, return_single_ensemble=True)

Combine multiple constraints or tune ``force_constant``/``guidance`` settings to
steer sampling toward experimental observables. Constraints are not supported
by the ``dpmpp`` sampler. Visit :doc:`constraints`
for a catalogue of available restraints and tuning advice.

Saving and Loading Ensembles
------------------------------

Saving Ensembles
~~~~~~~~~~~~~~~~~

Save ensembles in STARLING format for later use:

.. code-block:: python

    # Save with default options
    ensemble.save("my_ensemble")
    
    # Save with compression for smaller file size
    ensemble.save("my_ensemble_compressed", compress=True)
    
    # Auto-save during generation; "results" must already exist, and each
    # ensemble is written as results/<name>.starling (here sequence_1.starling)
    ensembles = generate(
        sequence, 
        conformations=100, 
        output_directory="results"
    )

    # Just the structure files: results/sequence_1_STARLING.pdb and .xtc are
    # written, but not sequence_1.starling. What the .starling file records
    # about how the ensemble was made goes into results/starling_info.txt
    ensembles = generate(
        sequence,
        conformations=100,
        output_directory="results",
        write_starling_file=False
    )

:meth:`~starling.structure.ensemble.Ensemble.save` treats anything after the
last ``.`` in its argument as an extension and replaces it, so include
``.starling`` yourself when a name contains dots (for example
``ensemble.save("NP_000537.3.starling")``). ``generate()`` does this for you
when it saves to ``output_directory``. Because sequence names become file
names, ``generate()`` rejects names containing ``/`` when ``output_directory``
is set.

With ``write_starling_file=False`` (``--no-starling`` on the command line) the
distance maps aren't saved anywhere, so only do this if the structure files
are all you need on disk; the ensembles ``generate()`` returns still have both.
See :ref:`structure-files-only` for what ``starling_info.txt`` holds.

Loading Ensembles
~~~~~~~~~~~~~~~~~

Load previously generated ensembles:

.. code-block:: python

    from starling.structure.ensemble import load_ensemble
    
    # Load an ensemble
    ensemble = load_ensemble("my_ensemble.starling")
    
    # Discard any stored 3D structures (the whole file is still read, so this
    # does not make loading faster)
    ensemble = load_ensemble("my_ensemble.starling", ignore_structures=True)
    
    print(f"Loaded ensemble with {len(ensemble)} conformations")

Output Files and Conversion
---------------------------

STARLING generates output in its native format, which can be converted to common molecular formats:

.. code-block:: bash

    # Convert to PDB trajectory
    starling2pdb example_ensemble.starling

    # Convert to XTC/PDB for molecular dynamics software
    starling2xtc example_ensemble.starling

    # Drop physically impossible reconstructed frames before writing
    starling2xtc example_ensemble.starling --remove-errors

Both ``starling2pdb`` and ``starling2xtc`` accept ``--remove-errors``, which
scans the reconstructed trajectory and discards any frames with physically
impossible inter-residue distances before the trajectory is written. If the
archive holds no structures, these commands reconstruct them from the distance
maps without relaxing them. See :doc:`cli` for details.

From Python:

.. code-block:: python

    # Save directly to PDB trajectory format
    ensemble.save_trajectory("my_structures", pdb_trajectory=True)
    
    # Save as PDB/XTC combination
    ensemble.save_trajectory("my_structures")

.. _relaxing-structures:

Relaxing structures
-------------------

STARLING predicts distance maps; 3D structures are reconstructed from them by
classical MDS followed by weighted SMACOF. This gets the global shape right but
leaves bonds compressed and beads too close together. Whenever structures
are made (the default), :func:`starling.generate` therefore relaxes each
structure by default (``relax="fast"``) with the Mpipi-GG force field while
restraining it to its STARLING distance map: a FIRE energy minimization
followed by 250 steps of Langevin thermalization at 300 K. This gives bond,
angle and dihedral distributions close to those of Mpipi-GG simulations while
leaving global dimensions essentially unchanged.

.. code-block:: python

    # relaxed structures (the default, relax="fast")
    ensemble = generate(sequence, return_structures=True, return_single_ensemble=True)

    # relaxed structures after the full, slower MDS step
    full = generate(sequence, return_structures=True, relax="full", return_single_ensemble=True)

    # raw MDS/SMACOF structures
    raw = generate(sequence, return_structures=True, relax=False, return_single_ensemble=True)

    # on CUDA, fuse the thermalization forces for faster relaxation of large jobs
    ensemble = generate(sequence, return_structures=True, compile_forces=True, device="cuda", return_single_ensemble=True)

There are two relaxation modes, which relax each structure in exactly the
same way and differ only in the reconstruction before it.
``relax="fast"`` (the default from STARLING 3.0.0; ``True`` means the same)
computes only the three eigenvectors the classical-MDS starting point needs
and runs 100 SMACOF iterations, leaving relaxation to finish the fit. SMACOF
does most of its work in its first few dozen iterations, and relaxation refits
every structure to its distance map anyway. ``relax="full"`` gets the starting
point from a full eigendecomposition and runs up to 300 SMACOF iterations,
which makes the reconstruction about 4x slower for long sequences without
changing the relaxed ensembles: across 20-380 residues and compact to expanded
ensembles the two modes match in fit to the distance maps, radius of gyration,
bond lengths and closest contacts. Individual conformations do differ, because
each lands on a different structure that fits its map about equally well.
Structures returned without relaxation always use the full reconstruction.

``relax`` has no effect with ``return_structures=False``. With
``remove_errors=True``, relaxation runs before the 3D error screen, so
conformations broken by MDS are repaired rather than discarded.

.. _relaxing-existing-ensembles:

Relaxing an existing ensemble
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Structures built from the distance maps after generation, by
:attr:`~starling.structure.ensemble.Ensemble.trajectory`,
:meth:`~starling.structure.ensemble.Ensemble.build_ensemble_trajectory`,
``starling2xtc`` or ``starling2pdb``, are **not** relaxed. Use
:func:`starling.minimizer.relax_ensemble <starling.minimizer.relax.relax_ensemble>` to relax an ensemble you have
already generated or loaded. It returns a new ensemble with relaxed structures
(the original is left untouched) plus a ``RelaxationResult`` with diagnostics:

.. code-block:: python

    from starling import load_ensemble
    from starling.minimizer import relax_ensemble

    ensemble = load_ensemble("my_ensemble.starling")
    relaxed, relaxation_result = relax_ensemble(ensemble)
    relaxed.save("my_ensemble_relaxed")
    relaxed.save_trajectory("my_ensemble_relaxed")

Tips and Troubleshooting
-------------------------

Common Issues
~~~~~~~~~~~~~~

* **Memory errors**: Reduce batch_size or conformations if you encounter CUDA out of memory errors. The VAE decodes ``VAE_DECODE_CHUNK_SIZE`` (default 16) conformations at a time; lowering it in ``~/.starling_weights/configs.py`` also helps on small GPUs, especially with constraints
* **Long sequences**: STARLING has a maximum sequence length of 380 residues (longer sequences are skipped with a warning); consider dividing long proteins into domains
* **Performance**: Use GPU acceleration when available for significantly faster generation
* **Invalid amino acids**: Only standard 20 amino acids are supported; other characters raise a ``ValueError``, except in FASTA files, where non-canonical residues are converted with a warning
