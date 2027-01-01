Getting Started
===============

Welcome to STARLING! This guide gives you the fastest path from a fresh
installation to your first ensemble and highlights the primary documentation
entry points for deeper dives.

What you will do
----------------

* Configure a Python environment and install STARLING
* Generate an ensemble from the command line
* Reproduce the same workflow in Python and inspect key outputs


Install STARLING
----------------

Follow the step-by-step instructions in :doc:`usage/installation` to
create a new conda environment or install directly with ``pip``. After
installation, confirm the CLI is reachable:

.. code-block:: bash

	 starling --help

If the command returns the usage banner, you are ready to generate ensembles.

Quickstart: command line
------------------------

The ``starling`` executable is the fastest way to create conformational
ensembles.

.. code-block:: bash

	 mkdir -p results
	 starling MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK \
			 -c 100 \
			 --outname example_ensemble \
			 --output_directory results

Key flags:

* ``-c``/``--conformations`` – number of structures to sample (default 400)
* ``--ionic_strength`` – ionic strength in mM (default 150; STARLING was trained at 20, 150 and 300 mM)
* ``--no-structures`` – skip the 3D structures. By default (from STARLING 3.0.0) STARLING writes 3D coordinates alongside the distance maps, as a .pdb file (single topology file) and a .xtc file (compressed trajectory format). These structures are relaxed with the Mpipi-GG force field; add ``--no-relax`` to skip that. ``-r``/``--return_structures``, which used to switch the structures on, is still accepted and changes nothing.

The CLI writes ``.starling`` archives and (unless ``--no-structures`` is given) PDB/XTC files into the
selected output directory, which must already exist. A more detailed walkthrough lives in
:doc:`usage/cli`.

Quickstart: Python API
----------------------

The Python interface mirrors the CLI and exposes richer programmatic control.

.. code-block:: python

	 from starling import generate, load_ensemble

	 sequence = "MQDRVKRPMNAFIVWSRDQRRKMALENPRMRNSEISKQLGYQWKMLTEAEKWPFFQEAQKLQAMHREKYPNYKYRPRRKAKMLPK"
	 # the ensemble comes with 3D structures, which are the output to use
	 # (return_structures=False skips them)
	 ensemble = generate(sequence, conformations=100, ionic_strength=150, return_single_ensemble=True)

	 # radius of gyration of every conformation, worked out from the structures
	 mean_rg = ensemble.trajectory.get_radius_of_gyration().mean()
	 print(f"Mean Rg: {mean_rg:.2f} Å")

	 # the .starling file keeps the structures
	 ensemble.save("example_ensemble")
	 reloaded = load_ensemble("example_ensemble.starling")

.. important::

   From STARLING 3.0.0, the 3D structures are the output to trust. They're
   refined as they're built, which makes them more accurate than the distance
   maps they come from, so STARLING now makes them by default. Analyse them
   rather than the maps; :ref:`use-the-structures` explains why and how.

Coming from STARLING 2.0.2? ``generate(sequence, return_structures=False)`` or
``starling <sequence> --no-structures`` gives you distance maps only, as 2.0.2
did by default, and :ref:`matching-2-0-2` covers everything else that changed.

The :doc:`usage/ensemble_generation` page explains batching, GPU control,
and performance tuning. :doc:`usage/ensemble` covers the analysis helpers
available on the ``Ensemble`` class.

Where to go next
----------------

* :doc:`usage/constraints` – steer sampling with experimental restraints.
* :doc:`usage/performance` – enable PyTorch compilation for repeat jobs.
* :doc:`usage/sequence_encoder` – extract ensemble-aware sequence embeddings for downstream analysis.	
* :doc:`usage/search` – index large databases and retrieve related sequences with FAISS-powered search.
* :doc:`usage/possible_issues` – troubleshoot installation or runtime hiccups.
	
	
How to cite
----------------

If you find STARLING useful, please consider citing the following:


**Accurate predictions of disordered protein ensembles with STARLING**. Novak, B., Lotthammer, J. M., Emenecker, R. J. & Holehouse, A. S.  **Nature** 652, 240-250 (2026).

**Physics-driven coarse-grained model for biomolecular phase separation with near-quantitative accuracy** Joseph, J. A., Reinhardt, A., Aguirre, A., Chew, P. Y., Russell, K. O., Espinosa, J. R., Garaizar, A. & Collepardo-Guevara, R. Nat. Comput. Sci. 1, 732–743 (2021) (*Coarse-grained model from which STARLING was trained - PLEASE cite this alongside STARLING*)


  

  

	
