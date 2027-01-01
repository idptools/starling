# Changelog

This file contains our changelog for STARLING

# STARLING 3.0.0

Release date: December 31st 2026. Previous release: 2.0.2 (June 2026).

This is everything that changed between August 17th 2026 and the release, in three sections: new features, code re-organization and improvement, and bug fixes. Within each section, related changes sit together, and every change gives the date it was introduced, what changed, why, how, and what it means for you.

## What to know when upgrading from 2.0.2

- **3D structures are made by default**, and they are the output to use. `generate()` returns them unless `return_structures=False`, and `starling` writes `.pdb`/`.xtc` files unless `--no-structures` is given. Runs take longer than before for that reason.
- **Structures are different, and better.** They are rebuilt with a weighted reconstruction and then relaxed and thermalized under Mpipi-GG, so they will not match structures from 2.0.2. Relaxation has two modes, `fast` (the default) and `full` (slower); `relax=False` or `--no-relax` skips it.
- **Unconstrained distance maps change for a given seed**, because the models were being run in training mode (random ionic-strength masking) and because few-step DDIM/PLMS grids now start from pure noise. DDIM with 30 steps keeps its timestep grid.
- **Constrained ensembles change**, and meet their targets far more closely, because guidance was reworked.
- **`HelicityConstraint` now gives real helices**, and `StructureConstraint` (experimental) holds a folded domain from a PDB file.
- **Kirkwood-Riseman hydrodynamic radii are larger** by N/(N-1).
- **protfasta 0.1.28 or later is required**, and scikit-learn is no longer a dependency.
- **To run the way 2.0.2 did:** `generate(seq, return_structures=False)` or `starling <seq> --no-structures` gives distance maps only (the 2.0.2 default), and `generate(seq, relax=False)` or `starling <seq> --no-relax` gives structures with no force field (2.0.2's `-r`). In six tests (400 conformations each) the mean Rg from 3.0.0's maps was within 2% of 2.0.2's and the mean end-to-end distance within 3%, which is sampling noise. The README and docs have a section on this ("Getting STARLING 2.0.2 behaviour").
- **Removed or changed calls:** `generate(num_cpus_mds=..., num_mds_init=...)` and `--num-cpus`/`--num-mds-init` (they tuned the old reconstruction), `ensemble_encoder(output_directory=...)`, the `search-gpu` extra, samplers' `sample(labels=...)` (now `sequence`), the UNet and continuous-diffusion model code, and the `starling-sample` and `ae-train` commands.

## 1. New features

### 3D structures are the primary output

#### `generate()` returns 3D structures by default

- **Date:** December 30th 2026
- **What:** `return_structures` now defaults to `True` (`starling/frontend/ensemble_generation.py`). A plain `generate(sequence)` gives an ensemble with relaxed structures, and with an `output_directory` it writes `<name>_STARLING.pdb` and `<name>_STARLING.xtc` next to `<name>.starling`.
- **Why:** The structures are refined as they are built (weighted reconstruction, then Mpipi-GG relaxation; see below), which makes them the more accurate output, and helices and folded domains from constraints exist only in them. A default that left them out pointed people at the wrong output.
- **How:** Only the default changed; the code path is the one `return_structures=True` always took. Building structures draws its own random numbers, so the distance maps are the same either way.
- **Consequences:** Existing scripts that call `generate()` without `return_structures` now get structures, write two more files per sequence when saving, and take longer. Pass `return_structures=False` for the distance maps alone. Tests are in `starling/tests/test_structures_by_default.py`.

#### The `starling` command builds structures unless `--no-structures` is given

- **Date:** December 30th 2026
- **What:** `starling <sequence>` now writes `.starling`, `.pdb` and `.xtc`. The new `--no-structures` flag writes only the `.starling` archive. `-r`/`--return_structures` is still accepted and changes nothing (`starling/scripts/starling_main_cli.py`).
- **Why:** To match `generate()`, and so that the command line gives the recommended output without a flag.
- **How:** Structures are built unless `--no-structures` is set. `-r` together with `--no-structures` is an error. Relaxation is on by default with the structures, so `--relax` and `--compile-forces` no longer need `-r`; both are errors with `--no-structures`, as `--compile-forces` still is with `--no-relax`.
- **Consequences:** Commands that used `-r` run as before. **Scripts that ran `starling` without `-r` to get only `.starling` files will now also get `.pdb`/`.xtc` files and take longer; add `--no-structures` to keep the old behaviour.**

#### `--no-starling`: save the structure files without the `.starling` archive

- **Date:** December 31st 2026
- **What:** `starling <sequence> --no-starling` writes `<name>_STARLING.pdb` and `<name>_STARLING.xtc` but not `<name>.starling`. The metadata the archive would have held goes into a plain-text file, `starling_info.txt`, in the output directory. `generate()` has the same switch as `write_starling_file=False`.
- **Why:** With structures as the output to use, the archive is often not wanted, and it is the larger file. But it is also the only record of how an ensemble was made, so that record is kept.
- **How:** `append_starling_info()` in `starling/utilities.py` writes one block of `KEY : value` lines per ensemble: `NAME`, `SEQUENCE`, `NUMBER_OF_RESIDUES`, `NUMBER_OF_CONFORMATIONS`, `IONIC_STRENGTH_MM`, `VERSION`, `DATE`, `DEFAULT_ENCODER_WEIGHTS_PATH`, `DEFAULT_DDPM_WEIGHTS_PATH` and `STRUCTURE_FILES`. The file is appended to, never overwritten, so a directory that takes several runs keeps a block for each ensemble. `--no-starling` with `--no-structures` is an error (as is `write_starling_file=False` with `return_structures=False` and an `output_directory`), because nothing would be saved.
- **Consequences:** Nothing changes unless the option is used. With it, the distance maps are not saved anywhere, so the result cannot be loaded with `load_ensemble()` or read by the `starling2*` converters; the structure files are identical to those of a normal run with the same seed. Re-running under the same name adds a second block for that name, and the one with the later `DATE` describes the files on disk. Tests are in `starling/tests/test_no_starling_file.py`.

#### The docs say to use the structures, not the distance maps

- **Date:** December 30th 2026
- **What:** The documentation now says up front that from 3.0.0 the 3D structures are the output to trust (`docs/usage/ensemble_generation.rst`, `docs/usage/ensemble.rst`, `docs/getting_started.rst`, `docs/usage/cli.rst`, `README.md`, the `return_structures` entry of `generate()`).
- **Why:** Earlier advice was to rely on the distance maps, because structures rebuilt from them had compressed bonds and overlapping beads. That is no longer true.
- **How:** A new section explains the reasons: a distance map carries an independent error on every distance and so is not exactly a 3D object; reconstruction fits it with the best-predicted distances weighted most; Mpipi-GG relaxation then gives local geometry close to that of simulations; and helices and folded domains from constraints exist only in the structures. Examples and option tables were updated, and every example was run.
- **Consequences:** Three things to watch for, all documented. The analysis methods on `Ensemble` (`radius_of_gyration()`, `rij()` and the rest) still read the distance maps, so structures are analysed through `Ensemble.trajectory`. Structures built after generation are not refined. For global dimensions the two agree (average Rg and end-to-end distance within 1%), so the maps remain fine for those.

### Building and relaxing 3D structures

#### Weighted coordinate reconstruction

- **Date:** October 2nd 2026
- **What:** 3D structures are rebuilt from distance maps by classical MDS followed by weighted SMACOF (`starling/structure/coordinates.py`, `starling/structure/weighted_stress.py`).
- **Why:** The earlier unweighted reconstruction assigned equal absolute weight to every distance, which compressed bonds and broke chains. This was a first-attempt solution to an issue Davide Mercadante and Mina Cullen identified in July 2026 (thanks, and full credit to Davide and Mina for this).
- **How:** Each distance is weighted by the inverse square of its empirical map error, so accurately predicted short-range distances count for more. Classical MDS supplies a deterministic starting structure, and batched Torch SMACOF refines it. The production coefficients come from a reproducible posterior-sample fit on 192 sequences, with 48 more for validation; the calibration runner, family-separated validation, frozen selection manifest, provenance and per-sequence results are in `devtools/scripts/` (methods in `devtools/scripts/weighted_reconstruction.md`).
- **Consequences:** CPU, CUDA and MPS use the same reconstruction path. The broken chains and much of the bond compression are gone. Structures differ from 2.0.2. Samplers and model weights are unchanged: this is coordinate reconstruction, not a change to diffusion sampling. README, API, usage and Docker guides were updated.

#### Mpipi-GG relaxation of 3D conformations

- **Date:** September 28th 2026
- **What:** A new `starling.minimizer` package energy-minimizes each conformation under Mpipi-GG while holding its global shape to the STARLING distance map. `relax_ensemble(ensemble)` returns a new `Ensemble` with relaxed structures plus a `RelaxationResult` (`.summary()` gives a before/after report), and `relax_conformations(coordinates, sequence, reference_distances=...)` works on raw coordinates in Å.
- **Why:** STARLING's distance maps have good local geometry (bonds are 3.85 ± 0.02 Å), but reconstructed structures did not. With the unweighted reconstruction, bonds came out at about 3.1-3.2 ± 0.5-0.7 Å, non-bonded beads overlapped (about 10 pairs closer than 0.6σ per FUS LCD conformation), and 5-20% of frames had a bond over 6 Å. Even with the weighted reconstruction, bonds are short and spread out and some beads sit too close (α-synuclein: 3.52 ± 0.17 Å and about 2.5 pairs closer than 4 Å per conformation).
- **How:** A local reimplementation of the Mpipi-GG force field (harmonic bonds, Wang-Frenkel with a 3σ cutoff, Debye-Hückel with a 35 Å cutoff, bonded neighbours excluded), with flat-bottomed harmonic restraints on every residue pair at least 4 apart in sequence. It runs batched in PyTorch on CUDA, MPS or CPU with a locally written FIRE 2.0 minimizer. The Wang-Frenkel parameters are a plain-text copy of the FINCHES GGv1 set (`starling/minimizer/data/mpipi_gg_pairs.tsv`), so STARLING does not depend on FINCHES; epsilon is stored in kcal/mol (the native LAMMPS units, and what the FINCHES pickles hold despite their docstrings) and converted to kJ/mol on load.
- **Consequences:** On real ensembles, minimization shortens bonds to 3.80 ± 0.02 Å and removes every clash while changing $R_g$ by about 0.1% per conformation, and broken-chain frames are repaired rather than discarded. 400 conformations of a 163-residue IDR take about 25 s on MPS, including the MDS build. Covered by 31 tests in `starling/tests/test_minimizer.py` (parameters, including an exact comparison with FINCHES when installed; energies against a NumPy reference; analytic forces against autograd; exclusions; restraints; and the `generate()`/CLI wiring).

#### `relax` option for `generate()` and the command line

- **Date:** September 28th 2026 (introduced); October 10th 2026 (on by default on the command line)
- **What:** `generate(relax=...)` and `--relax`/`--no-relax` relax structures as they are generated (`starling/frontend/ensemble_generation.py`, `starling/inference/generation.py`, `starling/scripts/starling_main_cli.py`).
- **Why:** So that the `.xtc`/`.pdb` and `.starling` outputs carry relaxed structures without a second step.
- **How:** Each structure is relaxed restrained to the distance map it was built from. With `remove_errors`, relaxation runs before the 3D error screen. `generate()` relaxed by default from the start; the command line needed `--relax` until October 10th, when it began relaxing by default as well. `--ionic_strength` takes floats and `--disable_progress_bar` also hides the per-step bar from the same date.
- **Consequences:** Relaxation is on whenever structures are made (in the `fast` mode by default; see below); `relax=False` or `--no-relax` gives the raw reconstructed structures. Conformations that reconstruction broke are repaired and kept rather than discarded and resampled (on α-synuclein with the earlier unweighted reconstruction, 50 conformations went from a worst bond of 19.8 Å to 3.95 Å with none discarded). Structures built later from an archive (`Ensemble.trajectory`, `build_ensemble_trajectory()`, `starling2xtc`, `starling2pdb`) are not relaxed.

#### Relaxation thermalizes structures after minimizing them

- **Date:** October 3rd 2026
- **What:** `relax_conformations()` follows minimization with 250 steps (5 ps) of BAOAB Langevin dynamics at 300 K under the same force field and restraints (`starling/minimizer/langevin.py`, `starling/minimizer/relax.py`).
- **Why:** Minimization leaves every conformation at a zero-temperature minimum, so relaxed bonds were far narrower than in Mpipi-GG simulations (0.380 ± 0.003 nm against 0.386 ± 0.018 nm, pooled over 200 natural IDRs).
- **How:** A short Langevin run after FIRE. `thermalization_steps=0` gives the previous minimized-only structures; `temperature_K` and `seed` control the run.
- **Consequences:** On 20 natural IDRs this restores the thermal bond spread (0.0175 nm against 0.0177 nm in simulations) and brings the angle and dihedral distributions 5x and 3x closer to the simulations, at the cost of a slightly larger change in Rg (0.3% on average, at most about 3%). Longer runs (1000 or 2500 steps) changed none of this. Applies to `generate()` and the command line.

#### Two relaxation modes: `relax="fast"` (the default) and `relax="full"`

- **Date:** October 10th 2026 (fast mode introduced, alongside a default then called `"standard"`); December 31st 2026 (fast made the default, and `"standard"` renamed `"full"`)
- **What:** `relax` names a mode: `"fast"` (the default, and what `True` means), `"full"` (optional, and slower), or `False` for the raw MDS structures. On the command line, `--relax` takes an optional mode (`--relax` alone means `fast`), so `--relax full` asks for the slower one.
- **Why:** For long sequences most of the reconstruction time went on a full eigendecomposition and SMACOF iterations that relaxation makes redundant, since relaxation refits every structure to its map anyway. The relaxed ensembles from the two modes match, so the quicker one is the default.
- **How:** Both modes relax identically and differ only in the reconstruction before it. Fast computes a small block of leading eigenvectors by subspace iteration (eight, of which three are kept; `initialization="subspace"`, also available in `distance_matrix_to_3d_structure_torch_mds()`), then up to 100 SMACOF iterations. Full uses a full eigendecomposition of each map's Gram matrix, then up to 300 SMACOF iterations (`starling/inference/generation.py`, `starling/structure/coordinates.py`). The default is one constant, `DEFAULT_RELAX_MODE`, shared by `generate()` and the command line.
- **Consequences:** On 400 conformations on an RTX A4000, MDS was 3.7-4.1x faster in the fast mode, and `generate(return_structures=True)` 11% faster for α-synuclein and 23-25% faster at 380 residues. On an M-series Mac (100 conformations) the two were level for α-synuclein and fast was 17% faster at 380 residues. Fast starting structures match the full eigendecomposition's to within 1.5e-4 of the largest distance. Across 20-380 residues and compact to expanded ensembles, relaxed fast ensembles match full ones in fit to the maps (within 4%, and 1% from 100 residues up), Rg (1.2%), bond lengths and closest contacts; individual conformations differ, since each lands on a different structure that fits its map about equally well. Because relaxed averages barely distinguish even a badly broken reconstruction, `test_smacof_envelope.py` also checks the fast mode before relaxation. Unrelaxed structures, and `relax_ensemble()`, always use the full reconstruction. `relax="standard"`, which only ever existed in development versions, is no longer accepted.

#### Optional whole-force fusion for CUDA thermalization

- **Date:** October 3rd 2026
- **What:** `compile_forces=True` (`--compile-forces`) has PyTorch compile the float32 force calculation used in thermalization.
- **Why:** Sustained throughput on large CUDA jobs.
- **How:** The compiled calculation replaces the reusable Triton kernel for thermalization; FIRE stays eager. A failure warns and falls back before thermalization draws noise, and relaxation results record the number of compiled batches.
- **Consequences:** Compilation adds startup time, so it only pays for long runs. The force field and the 250-step default are unchanged. It needs structures, relaxation and a CUDA device.

### Constraints

#### `HelicityConstraint` now gives helices

- **Date:** November 24th 2026
- **What:** A `HelicityConstraint` region comes out as a right-handed α-helix in the 3D structures (`starling/inference/constraints.py`, `starling/structure/helix.py`, `starling/minimizer/helix_restraints.py`).
- **Why:** STARLING's distance maps cannot hold the local geometry of an α-helix: the VAE was trained on Mpipi-GG simulations, which have none, and a true helix passed through it comes back with residues i and i+3 about 7.4 Å apart rather than 5.05 Å. The old constraint also gave left-handed helices half the time and compacted the chain.
- **How:** The constraint works in two places. During sampling, guidance gives the region the length and thickness of a helix in the maps (four gradient iterations per step over the second half of sampling: `iterations`, `guidance_start=0.5`). When structures are made, the region is rebuilt as an ideal right-handed helix (`build_helices`: a conformation is mirrored if its region is closer to a left-handed helix, and the ideal helix is superimposed on the residues it replaces) and held during relaxation. Mpipi-GG would pull a helix apart, so `relax_conformations(helical_regions=...)` switches off the non-bonded terms between residues of the same helix (`MpipiGG(excluded_pairs=...)`) and holds them with harmonic restraints (`HelixRestraints`).
- **Consequences:** On an 85-residue sequence with a 20-residue helix (100 conformations), the region's distance RMSD to an ideal helix went from 3.9 ± 2.0 Å (5.8 Å unconstrained) to 1.3 ± 0.3 Å in the maps, against 1.2 Å for a true helix passed through the VAE, and from 3.9 Å to 0.22 ± 0.03 Å in the relaxed structures, where i to i+3 averages 5.08 Å. Every helix is right-handed, and the chain's Rg barely moves (25.6 to 25.2 Å; the old guidance compacted it to 23.7 Å). Generation took 1.8x as long as before (140 s against 77 s on an M-series Mac; 12 s unconstrained). Structures built later from the maps alone have no helix.

#### `StructureConstraint` (experimental): a folded domain from a PDB file, with disordered regions around it

- **Date:** November 25th 2026
- **What:** `StructureConstraint.from_pdb("1ubq.pdb", n_terminal=..., c_terminal=..., loops={9: "GSGS..."})` reads the C-alpha atoms of one chain, adds the disordered residues asked for, and gives the full sequence as `constraint.sequence`; generating with it gives an ensemble in which the folded part is the same in every conformation and the rest is disordered. `domains=[(1, 59), (81, 164)]` (PDB residue numbers) holds each domain rigid on its own, so domains can move relative to one another. The pieces are usable on their own: `structure_template_from_pdb()`, `StructureTemplate`, `RigidGroup`, `build_rigid_groups()`, and `relax_conformations(rigid_groups=...)` (`starling/inference/constraints.py`, `starling/structure/template.py`, `starling/structure/rigid_groups.py`, `starling/minimizer/group_restraints.py`).
- **Why:** To generate disordered tails, linkers and loops around a folded domain whose structure is known. **This is experimental:** the folded domain is held as it is in the PDB file, but how the disordered regions interact with it has not been validated, and the way it is called may change.
- **How:** As with helices, the constraint works in two places, because the maps can only hold a folded domain approximately (ubiquitin passed through the VAE comes back 1.5 Å, RMSD, from itself).
  - *During sampling*, guidance pulls every pair of residues in the same rigid group towards its distance in the structure. Writing the domain's distances into the decoded maps and re-encoding at every step was tried and was worse (8 Å against 2.9 Å, with distorted bonds).
  - *When structures are made*, the exact distances are written into the maps before SMACOF, which fits them 100 times harder than the rest (the rebuilt domain is then 0.1 Å, C-alpha RMSD, from the structure, against 2.8 Å at equal weight); mirror-image conformations are mirrored back; the known coordinates are superimposed on each group; disordered residues that landed inside a domain are moved out along rays from its centre; and relaxation holds each group at its own distances with the non-bonded terms inside it switched off (`GroupRestraints`, which `HelixRestraints` is now a special case of).
  - *Global-shape restraints act only within each disordered region* (`DistanceRestraints(pair_mask=...)`). The sampled distances between a disordered residue and a domain were made for the approximate domain in the map and cannot all hold against the exact one: SMACOF left the bond joining a tail to ubiquitin 6.5 Å long on average, and holding those distances left it more than 1 Å too long in 13 of 32 conformations. Holding only pairs within each tail left 3, and also moving overlapping residues out of the domain first left none. Clipping the offending distances, freeing only the residues next to the domain, and a soft-core first stage were each tried and left 3 to 12.
- **Consequences:** With ubiquitin (1UBQ, 76 residues) between a 32- and a 40-residue tail, 100 conformations: the domain's distances are 2.7 ± 0.5 Å (RMSD) from the crystal structure's in the maps (27.0 ± 7.5 Å unconstrained), and its C-alpha atoms are 0.24 ± 0.02 Å from the crystal structure in the relaxed structures; no domain is a mirror image; bonds are 3.82 ± 0.16 Å (3.82 ± 0.17 Å unconstrained); no tail residue is closer than 4.3 Å to the domain. The same held for GB1 (2GB1), lysozyme (1LYZ), ubiquitin with a 23-residue loop, and T4 lysozyme (2LZM) as two rigid domains with a linker, and with PLMS, `relax="fast"`, small batches, and alongside `RgConstraint` or a `HelicityConstraint` in a tail. Things to know:
  - It is slow: 307 s with `remove_errors=True` against 13 s unconstrained on an M-series Mac. `iterations=2, guidance_start=0.5` costs a quarter of the guidance and gives the same domain in the structures, with maps about 1 Å further from it.
  - One conformation in 100 had a tail caught against the domain where they join, leaving two bonds about 6 Å long; `remove_errors=True` replaces such conformations.
  - Where a disordered region sits relative to a domain shifts during relaxation, by about 3 Å on average, and the bond joining a tail to a domain averages 0.1 to 0.2 Å longer than other bonds.
  - The distance maps are left as sampled, so they, and structures built later from them alone, hold the domain only approximately.
  - With `relax=False` the bonds joining a domain to its neighbours are left several Angstroms too long (with a warning).
  - Relaxation with rigid groups uses the eager forces on CUDA, since the fused kernel cannot leave pairs out of the global restraints (not yet run on a CUDA machine).
  - Non-standard residues and insertion codes in the PDB file are refused.

#### `fraction_of_conformers`: a constraint applied to only some of an ensemble

- **Date:** December 26th 2026
- **What:** Every constraint takes `fraction_of_conformers` (default 1.0, any value from 0 to 1). `HelicityConstraint(30, 50, fraction_of_conformers=0.2)` with 100 conformations gives an ensemble whose first 20 conformations have the helix and whose other 80 were generated without the constraint (`starling/inference/constraints.py`, `starling/inference/generation.py`).
- **Why:** A constraint was all or nothing, so a partly populated helix (or any feature present in some of an ensemble) had to be made by generating two ensembles and joining them by hand.
- **How:** The argument lives in the `Constraint` base class, so every constraint shares it. `split_conformers_by_constraint()` divides an ensemble into consecutive groups of conformations that share the same constraints, and `generate()` generates each group as an ensemble of its own and joins them. The count is `fraction_of_conformers * conformations` rounded to the nearest whole number, with a warning if that turns a fraction above 0 into none or one below 1 into all. In a list, each constraint keeps its own fraction and is applied to the first so-many conformations, so the constrained sets are nested (with 0.2 and 0.5, the first 20% have both and the next 30% the second alone).
- **Consequences:** Helices and folded domains are built and held only in the conformations that have them, `remove_errors=True` replaces a discarded conformation with one that has the same constraints, and guidance is only run for the conformations a constraint applies to. With every fraction at 1 nothing changes: the same seed gives the same ensemble. Samplers called directly still guide every conformation they are given. Tests are in `starling/tests/test_constraint_fraction.py`.

#### `iterations` for every constraint

- **Date:** November 24th 2026
- **What:** Each constraint takes `iterations`, the number of gradient iterations per guided step (default 1).
- **Why:** Stiff or many-distance constraints (a helix, a folded domain) need more than one gradient step per denoising step to be met.
- **How:** The sampler repeats the guidance update that many times per step. A `MultiConstraint` uses the most that any of its active constraints asks for.
- **Consequences:** Guidance costs one VAE decode and backward pass per iteration, so cost scales with it. `HelicityConstraint` and `StructureConstraint` default to four.

#### Helix helpers: `helix_coordinates()` and `build_helices(mirror=False)`

- **Date:** November 24th 2026 (`helix_coordinates`); November 25th 2026 (`mirror=False`)
- **What:** `starling.utilities.helix_coordinates()` returns the Cα coordinates of the ideal right-handed α-helix that `helix_dm()` is the distance map of. `build_helices(mirror=False)` builds right-handed helices without mirroring the conformation.
- **Why:** Building helices in 3D needs coordinates, not just distances; and a folded domain already fixes a conformation's handedness, so it cannot also be mirrored to make a helix right-handed.
- **How:** Both are small additions to `starling/utilities.py` and `starling/structure/helix.py`.
- **Consequences:** A `HelicityConstraint` can be used in the same ensemble as a `StructureConstraint`.

#### Demos and documentation for constraints

- **Date:** November 25th 2026
- **What:** Two demos and new documentation. `demos/structure_constraint/structure_demo.py` generates ubiquitin with two tails, with and without the constraint, prints the comparison and draws it. `demos/helix_constraint/helix_demo.py` makes ensembles of the TDP-43 low-complexity domain (residues 267-414) with its conserved-region helix (residues 321-340) populated 20%, 50% and 100% of the time, next to an unconstrained one. `docs/usage/constraints.rst` and `README.md` explain how to get a helix in only some of the conformations and give six examples of setting up a `StructureConstraint`.
- **Why:** To show the new constraints working end to end, with numbers.
- **How:** The helix demo generates each fraction of the conformations with the constraint and the rest without, and joins them. The documented examples cover one tail, a loop, two domains with a linker, use alongside a `HelicityConstraint` or `RgConstraint`, cheaper guidance, and a template built by hand from two copies of a domain; every example was run.
- **Consequences:** In the helix demo, with 100 conformations per ensemble, the measured helical fraction of the region is 0.200, 0.499 and 0.999 (a residue counts as helical if it is in a run of seven within 1 Å, C-alpha RMSD, of an ideal right-handed helix), no helix is left-handed, and no bond is more than 1 Å from 3.81 Å. Demo output goes into `output/` directories that git ignores.

### Sampling

#### DPM-Solver++(2M) sampler

- **Date:** October 3rd 2026
- **What:** Deterministic second-order sampling through `generate(..., sampler="dpmpp", steps=12)` and `--sampler dpmpp` (`starling/samplers/dpmpp_sampler.py`).
- **Why:** A second-order solver can use fewer model evaluations (12 steps in the example above, against DDIM's default of 30).
- **How:** It uses the existing models and decoding.
- **Consequences:** Constraints are explicitly unsupported with this sampler. DDIM with 30 steps remains the default, pending final validation of DPM++.

#### `seed` for `generate()` and the command line

- **Date:** October 10th 2026
- **What:** `generate(seed=...)` and `--seed`.
- **Why:** Runs could only be repeated by seeding PyTorch's global generator, which ties a run's reproducibility to everything else the process draws from it.
- **How:** With a seed, all sampler noise comes from its own generator, and PyTorch's global random state is left alone. Seeds must lie in [0, 2**64). The samplers (and `ddim_update()`) take the generator as `generator=`.
- **Consequences:** The same seed reproduces the same ensembles on the same hardware and settings. Without a seed, sampling still draws from the global generator, so `torch.manual_seed()` upstream works as before.

#### `remove_errors`: discard impossible conformations and replace them

- **Date:** August 21st 2026
- **What:** `generate(..., remove_errors=True)` and `--remove-errors` discard conformations containing physically impossible inter-residue distances and generate replacements, so the number returned still matches the number asked for (`starling/scripts/starling_main_cli.py`, `starling/inference/generation.py`, `starling/frontend/ensemble_generation.py`).
- **Why:** The existing `--remove-errors` on `starling2xtc`/`starling2pdb` works on an archive that already exists, so it can only remove frames, not replace them.
- **How:** Screening runs in two stages: `Ensemble.check_for_errors()` on the raw distance maps, then, when structures are made, `Ensemble.check_for_errors_trajectory()` on the 3D conformations. The cheap map screen runs first so reconstruction is only spent on conformations that already look plausible. Sampling and screening repeat for up to `DEFAULT_MAX_ERROR_FILTER_ROUNDS` (10) rounds.
- **Consequences:** Filtering happens before anything is written, so `.xtc`, `.pdb` and `.starling` outputs contain only conformations that passed. If the target cannot be met after 10 rounds a `RuntimeError` is raised rather than returning fewer conformations than requested. Documented in `README.md` and a new *Removing erroneous conformations* section of `docs/usage/cli.rst`; 14 tests in `starling/tests/test_remove_errors.py`.

### Installation and deployment

#### Offline and air-gapped use: `STARLING_OFFLINE`

- **Date:** August 21st 2026
- **What:** When `STARLING_OFFLINE` is set to a truthy value (`1`, `true`, `yes`, `on`), STARLING never attempts a network connection (`starling/configs.py`). Also new: `configs.is_offline()`, `configs.candidate_weights_paths()` and `configs.torch_hub_checkpoint_dir()`.
- **Why:** On machines without network access, a missing file led to a download attempt that failed on a dropped connection, with no indication of where the file should have been.
- **How:** A missing checkpoint or search artifact raises a `FileNotFoundError` listing every location searched and how to fix it. `_download_if_missing()` respects the setting for search artifacts too, naming the relevant `STARLING_FAISS_INDEX_PATH` / `STARLING_SEQSTORE_PATH` / `STARLING_FAISS_MANIFEST_PATH` override; an artifact that is present but fails its MD5 check is used with a warning rather than triggering a re-download. `torch_hub_checkpoint_dir()` resolves `TORCH_HOME` (and `XDG_CACHE_HOME`) at call time, so setting `TORCH_HOME` after importing `starling` is honoured.
- **Consequences:** STARLING can be deployed on air-gapped clusters. A new *Offline / air-gapped installation* section of `docs/usage/installation.rst` covers the weights search order, required filenames, shared read-only weight directories, the Zenodo search artifacts, the `torch.hub` protein language model cache (which `STARLING_OFFLINE` does not govern), Docker, and a table of environment variables. 20 tests in `starling/tests/test_offline_weights.py`, none of which touch the network.

#### Throughput benchmarks

- **Date:** October 10th 2026
- **What:** Simple scripts in `benchmark/` that measure conformers per minute on your own hardware: distance maps only (`benchmark_distance_maps.py`), structures with the fast reconstruction and relaxation, which is the default (`benchmark_mds_fast.py`), and structures with the full reconstruction (`benchmark_mds_full.py`). `run_all.py` runs all three and prints a comparison.
- **Why:** So that anyone can measure throughput on their own hardware, with and without structures.
- **How:** Each script times `generate()` end to end after an untimed warm-up and reports the median of several calls, using STARLING's defaults unless told otherwise.
- **Consequences:** See `benchmark/README.md`.

## 2. Code re-organization and improvement

### Samplers and generation code

#### Samplers share one base class

- **Date:** October 5th 2026
- **What:** DDPM, DDIM, PLMS and DPM++ derive from `BaseSampler` (`starling/samplers/base_sampler.py`).
- **Why:** Each sampler carried its own copy of sequence encoding, noise, the denoising loop, guidance, progress bars and decoding, which let them diverge (the PLMS fixes in section 3 are examples).
- **How:** `BaseSampler` handles everything shared; each sampler defines only its timesteps and one denoising step. Stateless helpers (input checks, the DDIM/PLMS timestep grid, the DDIM update) live in `sampler_utilities.py`. Every sampler is built the same way, `SAMPLERS[name](ddpm_model, encoder_model, n_steps, ionic_strength)` (DDPM ignores `n_steps`).
- **Consequences:** With the same seed DDPM, DDIM and DPM++ give the same output as before (DDIM to within float32 rounding of the final latent rescaling). `sample()` takes `sequence` rather than `labels`. Unused options were removed: DDIM's `repeat_noise` and `temperature`, DDPM's `return_all_timesteps`, PLMS's `schedule`, and `dynamic_thresholding_fn`.

#### One shared distance-map symmetrization

- **Date:** October 3rd 2026
- **What:** Generation, constraints and VAE training use one differentiable operation that reflects the upper triangle and zeros the diagonal (`starling/utilities.py`).
- **Why:** The same operation was written out separately in each place.
- **How:** A single function that does not modify its input and preserves device and dtype. Restraint reference normalization is owned by `DistanceRestraints` rather than repeated by relaxation.
- **Consequences:** No change in results; generation keeps its CPU output contract.

#### The sampling batch loop is its own function

- **Date:** August 21st 2026
- **What:** The batch loop was factored out of `generate_backend()` into `_sample_distance_maps()` (`starling/inference/generation.py`).
- **Why:** So the error-filtering loop can call it repeatedly.
- **How:** A straight extraction.
- **Consequences:** The default (unfiltered) path behaves as before.

### Reconstruction and relaxation internals

#### Reconstruction and relaxation compute in float32

- **Date:** October 3rd 2026
- **What:** MDS initialization, FIRE and thermalization compute in float32 on every device (`starling/structure/coordinates.py`, `starling/minimizer/relax.py`, `starling/minimizer/fused_forces.py`).
- **Why:** To run reconstruction and relaxation in one precision on every device, whatever the model-inference precision settings are.
- **How:** The eager CUDA force reduction avoids TF32 matrix multiplication whatever the model-inference precision settings are. FIRE rescales norms and power calculations to avoid overflow from clash forces. MPS eigensolver and pseudoinverse fallbacks run in float32 on the CPU; iterative reconstruction and relaxation use native device tensors. CUDA FIRE and thermalization share a fixed-tile force kernel reused across sequence lengths; if fusion is unavailable it warns and falls back to eager float32 before drawing noise. GPU MDS checks batch completion every eight iterations while freezing converged maps immediately.
- **Consequences:** Force-field parameters, the convergence tolerance and the 250-step default are unchanged. Seeded results remain reproducible but differ from the earlier float64 reconstruction and relaxation.

#### Eager relaxation avoids redundant pair-matrix operations

- **Date:** October 3rd 2026
- **What:** The force field and restraints do less repeated work per step (`starling/minimizer/forcefield.py`, `starling/minimizer/restraints.py`).
- **Why:** Speed.
- **How:** Wang-Frenkel coefficients and charged-pair indices are cached per sequence. Integer powers use squares, force derivatives are algebraically factored, and restraints use signed clamps. CUDA distances use direct coordinate differences; CPU and MPS keep `torch.cdist`.
- **Consequences:** Force-field parameters and cutoffs are unchanged.

#### Reconstruction hands over to relaxation without leaving the device

- **Date:** October 3rd 2026
- **What:** Coordinates stay on the device, in Angstroms, between MDS and relaxation (`starling/structure/coordinates.py`, `starling/inference/generation.py`, `starling/minimizer/relax.py`).
- **Why:** The round trip through the CPU between the two steps cost time for nothing.
- **How:** One conversion to nanometres at the generation boundary. Sampling uses batched symmetrization and one loop for full and partial batches. FIRE uses tensor masks for uphill steps and failed forces; Langevin checks accumulated non-finite-force flags at the output boundary.
- **Consequences:** Public return types, convergence criteria and reconstruction weights are unchanged.

#### Legacy reconstruction routes removed

- **Date:** October 2nd 2026
- **What:** The scikit-learn and Adam reconstruction routes, their unused helpers, the MDS comparison benchmark and obsolete API pages are gone.
- **Why:** The weighted Torch reconstruction replaces them on every device.
- **How:** Reconstruction uses one Torch implementation rather than separate device-specific algorithms. The unused CPU-worker and random-restart configuration was removed, along with the exploratory weighting implementations and ensemble-mean-bias fitting in devtools.
- **Consequences:** scikit-learn is no longer a runtime dependency. Options for CPU workers and restarts no longer exist, and the docs no longer mention them.

#### SMACOF's stopping rule is described as it behaves

- **Date:** October 10th 2026
- **What:** The stopping rule's documentation, constants and reporting were brought in line with what it does (`starling/structure/coordinates.py`).
- **Why:** Its `tol=1e-4` (Å²) is below float32 resolution for the stress of all but the shortest chains, so a map only stops early if its stress stops changing altogether; on STARLING maps about 95% of conformations run all 300 iterations. The code read as though it converged on tolerance.
- **How:** The defaults are now named constants, `smacof_converged()` reports which maps stopped early, and `generate(verbose=True)` prints how many ran to the cap. `starling/tests/test_smacof_envelope.py` holds 16 sequence cases (20 to 380 residues, compact WG repeats to expanded poly-E) to their measured reconstruction quality.
- **Consequences:** Nothing about the reconstruction changes (outputs are bit-identical). Any future change to the SMACOF settings has to be checked across lengths and ensemble dimensions.

### Model code cleanup

#### Unused model implementations removed

- **Date:** August 17th 2026
- **What:** Removed the continuous-time diffusion formulation (`starling/models/continuous_diffusion.py`: `ContinuousDiffusion` and its log-SNR schedules `beta_linear_log_snr`, `alpha_cosine_log_snr`, `karras_log_snr`); the pre-transformer UNet backbone (`starling/models/unet.py`, `starling/configs/unet/unet.yaml`: `UNetConditional`, `ResnetLayer`, `CrossAttentionResnetLayer`, `Downsample`, `ConditionalSequential`); and three orphaned modules: the VQ-VAE quantizer (`quantize.py`, `VectorQuantizer2`), the original ResNet encoder/decoder family (`resnets_original.py`, `Resnet18`-`Resnet152`), and the EMA helper (`ema.py`).
- **Why:** None of them is used by the released models, which use the discrete DDPM formulation (`starling/models/diffusion.py`) on the ViT backbone (`starling/models/vit.py`). The orphaned modules were not imported anywhere.
- **How:** The `continuous:` block was dropped from `starling/configs/diffusion/diffusion.yaml`, and the `unet` entry from the Hydra defaults in `starling/configs/configs.yaml`. `vit.py` imports `SinusoidalPosEmb` from `transformer.py` rather than from the UNet module. `setup_models()` in `starling/training/diffusion_train.py` returns only the diffusion model instead of a `(UNet, diffusion_model)` tuple. The matching entries in `docs/api.rst` and their autosummary stubs were deleted.
- **Consequences:** No user-facing behaviour of `starling`, `generate()` or `Ensemble` changes. `diffusion.type` only accepts `discrete`, and the `model_architecture.txt` written at the start of training records the diffusion model (ViT backbone plus sequence encoder) rather than the unused UNet.

#### Broken console commands removed

- **Date:** August 17th 2026 (entry points); August 21st 2026 (README)
- **What:** The `starling-sample` and `ae-train` commands are gone (`pyproject.toml`), and so are their rows in the README's training command table.
- **Why:** They pointed at `starling.training.vae_generate` and `starling.training.ae_train`, neither of which exists, so they failed when run.
- **How:** The entry points were deleted.
- **Consequences:** None for working installs; the commands never ran.

### Input handling and the command line

#### FASTA input with non-canonical residues warns

- **Date:** October 10th 2026
- **What:** Reading a FASTA file that contains non-canonical residues gives a warning for each sequence changed (`starling/frontend/ensemble_generation.py`).
- **Why:** The residues were converted or removed without saying so.
- **How:** The file is compared before and after cleaning, and the warning counts the conversions and removals.
- **Consequences:** The conversions themselves are unchanged (X to G, B to N, U to C, Z to Q; `*`, `-` and spaces removed).

#### `starling --info` reports the weights file that will be loaded

- **Date:** August 21st 2026
- **What:** `starling --info` prints the resolved local weights file (or `NOT FOUND LOCALLY`), whether offline mode is on, and the directories searched (`starling/scripts/starling_main_cli.py`).
- **Why:** It used to print `DEFAULT_ENCODER_WEIGHTS_PATH` / `DEFAULT_DDPM_WEIGHTS_PATH` verbatim, which was always a GitHub URL and said nothing about what was on disk.
- **How:** It prints what is found on disk rather than the configured default.
- **Consequences:** It is the natural first check when diagnosing a deployment.

#### `ensemble_encoder()` no longer takes `output_directory`

- **Date:** October 10th 2026
- **What:** The `output_directory` argument was removed (`starling/frontend/ensemble_generation.py`).
- **Why:** It was accepted but never wrote anything.
- **How:** The function returns the latents; save them yourself (for example with `np.save`).
- **Consequences:** Passing `output_directory` now raises a `TypeError`.

### Training and search

#### Training resumes, and VAE training clips gradients

- **Date:** October 10th 2026
- **What:** Diffusion training resumes from `last.ckpt` in the output directory, as VAE training does, and VAE training applies `trainer.gradient_clip_val` (`starling/training/`).
- **Why:** The two training scripts behaved differently, and a configured clip value was not being applied.
- **How:** Not recorded in more detail when the change was made.
- **Consequences:** An interrupted diffusion run picks up where it stopped if an earlier run left a checkpoint in the output directory.

#### `starling-search build` learns an OPQ rotation by default

- **Date:** October 10th 2026
- **What:** The command builds an OPQ index unless told otherwise.
- **Why:** To match `IndexBuilder.build_index()`; the command used to build plain IVF-PQ unless `--opq` was given.
- **How:** The default was flipped.
- **Consequences:** `--no-opq` builds the old index type.

### Packaging and dependencies

#### protfasta 0.1.28 or later is required

- **Date:** December 30th 2026
- **What:** The dependency is now `protfasta>=0.1.28` (`pyproject.toml`, `docs/requirements.txt`, `starling/frontend/ensemble_generation.py`).
- **Why:** From 0.1.28, `protfasta.read_fasta()` raises a `ProtfastaException` when converting a record's invalid residues leaves no sequence (for example a record that is only `*`), where it used to return an empty sequence.
- **How:** STARLING asks for the empty record back (`empty_sequence_action="ignore"`, which does not exist before 0.1.28).
- **Consequences:** Behaviour is as before: STARLING warns about what was removed and then raises its own `ValueError` naming the sequence and the file.

#### Licence metadata and extras

- **Date:** October 10th 2026
- **What:** The licence metadata says LGPL-3.0; the `search-gpu` extra is removed; the `train` extra includes `tabulate` (`pyproject.toml`).
- **Why:** The metadata did not match `LICENSE`. PyPI's `faiss-gpu` stops at 1.7.2, so the extra could not install a usable version. VAE evaluation imports `tabulate` when printing its summary.
- **How:** Edits to `pyproject.toml`.
- **Consequences:** Install GPU FAISS from conda.

### Documentation

#### Installation guides

- **Date:** August 21st 2026
- **What:** `docs/usage/installation.rst` shows both ways of installing from GitHub (the one-line `pip install git+...` form and clone-then-install, plus `pip install -e .`), and gains an *Installing the training dependencies* section; `docs/usage/cli.rst` gains a *Training tools (advanced)* section.
- **Why:** The page only described the clone-then-install route, although the README documented the one-line form, and `cli.rst` did not mention the training commands at all.
- **How:** The `train` extra is documented across `README.md`, `installation.rst` and `cli.rst`: installing it from PyPI, from GitHub via the PEP 508 `package[extra] @ url` form (including pinning a branch, tag or commit), and from a local clone (plain and editable).
- **Consequences:** The docs note that the brackets must be quoted in `zsh`.

#### Docstrings and docs corrected across the package

- **Date:** October 10th 2026 (docstrings and docs); August 17th 2026 (changelog description line)
- **What:** Docstrings and docs were corrected wherever they described parameters, defaults, units or behaviour the code does not have. The description line of the changelog, which was missing the package name, was fixed.
- **Why:** A systematic review of the whole codebase found many places where the two had drifted apart.
- **How:** Each was checked against the code.
- **Consequences:** No change in behaviour.

## 3. Bug fixes

### Sampling

#### Inference models were left in training mode

- **Date:** October 3rd 2026
- **What:** Loaded diffusion and VAE models now enter evaluation mode (`starling/inference/model_loading.py`).
- **Why:** In training mode the sequence encoder randomly masked the ionic strength 20% of the time during generation.
- **How:** The models are put into evaluation mode when they are loaded.
- **Consequences:** Predictions change relative to the incorrect training-mode behaviour. Model weights and sampler equations are unchanged.

#### DDIM and PLMS timestep grids: no near-zero-signal steps, and always a start from pure noise

- **Date:** October 3rd 2026 (DDIM cap); October 5th 2026 (PLMS uses DDIM's grid); October 10th 2026 (grids stretched to start in pure noise)
- **What:** The timestep grids DDIM and PLMS step through were corrected at both ends (`starling/samplers/ddim_sampler.py`, `starling/samplers/plms_sampler.py`, `starling/samplers/sampler_utilities.py`).
- **Why:** Two opposite problems. Grids that ran into near-zero-SNR timesteps amplified noise-to-data error and made high step counts unstable. And uniform grids whose first timestep still carried signal (sqrt(alpha_bar) > 0.02), and every quadratic grid, started too late: 10 steps started at timestep 901, 20 at 951 and 50 at 981, which biased the ensemble mean and made 1-step DDIM return its initial noise.
- **How:** Timesteps are capped at sqrt(alpha_bar) >= 0.01 (timestep 992 for the released model) and duplicate steps removed. PLMS uses DDIM's grid, including the cap. Grids that would start too late are stretched to start at the noisiest safe timestep, 992 (Lin et al. 2024). PLMS no longer draws random numbers that it then multiplied by zero.
- **Consequences:** DDIM-30 and PLMS-30 keep their grids, as do 100 steps and every count above 50. For uniform grids, every step count below 6 and some up to 50 change (8-10, 20, 24, 25, 27, 28, 35-37, 39-41 and 48-50), and PLMS step counts whose grid ran past the cap (12 or 31, which started at timestep 997) now start at 992. With the same seed, PLMS batches after the first start from different noise. PLMS now needs at least 20 steps (fewer made its spread blow up), DDIM warns below 10 steps, where its large deterministic steps narrow the ensemble, and invalid step counts and noise levels raise clear errors.

#### PLMS constraints now guide sampling

- **Date:** October 5th 2026
- **What:** Constraints act throughout PLMS sampling (`starling/samplers/plms_sampler.py`).
- **Why:** PLMS told constraints its own step count (for example 30) rather than the 1000 training timesteps that constraints schedule their guidance on, so guidance stayed off until the final step.
- **How:** PLMS passes training timesteps, as the other samplers do.
- **Consequences:** Constrained PLMS ensembles are now actually constrained.

#### PLMS was silently wrong with `set_compilation_options(mode="reduce-overhead")`

- **Date:** October 10th 2026
- **What:** PLMS gives correct results under CUDA graphs (`starling/samplers/base_sampler.py`).
- **Why:** CUDA graphs reuse one output buffer, so each model call overwrote the earlier predictions PLMS keeps, without any error.
- **How:** Model outputs and decoded maps are copied out of the buffer.
- **Consequences:** Results from PLMS with that compilation mode in earlier versions should not be trusted.

#### DDPM respects `show_per_step_progress_bar`

- **Date:** October 5th 2026
- **What:** DDPM hides its per-step bar when asked to, and reports its steps the same way as the other samplers.
- **Why:** It ignored the option.
- **How:** DDPM follows the same progress-bar handling as the other samplers.
- **Consequences:** Quieter logs for DDPM runs.

### Constraint guidance

#### Guidance evaluates its loss on the denoised estimate, and cannot overshoot

- **Date:** November 24th 2026
- **What:** Constraint guidance was reworked (`starling/inference/constraints.py`, `starling/samplers/base_sampler.py`).
- **Why:** Guidance decoded the noisy latents themselves into distance maps and took its gradient there. Those are not distance maps of anything until the last few steps: at the first step a 20-residue region decoded to maps 60 Å (RMSD) from the ones the model was heading for. The step size also had no limit other than a norm clip, so stiff constraints overshot: in one 64-conformation test `HelicityConstraint` ended further from a helix at `constraint_weight=10` (5.0 Å) and 100 (5.7 Å) than at 1 (3.5 Å), and the update applied after the last denoising step made the final maps worse.
- **How:** The loss is evaluated on the sampler's estimate of the clean latents (`Constraint.guide()`), the correction is carried into the noisy latents scaled by their signal level (as in diffusion posterior sampling), and a step is never longer than the Polyak step, loss / |gradient|². `Constraint.apply(latents, timestep)` is unchanged for callers that pass clean latents, apart from the overshoot limit.
- **Consequences:** Guided ensembles differ from earlier releases for the same seed, and constraints are met much more closely. On an 85-residue sequence with default settings: an end-to-end target of 90 Å gave 88.8 ± 12.0 Å and now gives 90.7 ± 0.4 Å; a distance target of 60 Å gave 55.9 ± 10.9 Å and now 60.4 ± 0.4 Å; an Rg target of 32 Å gave 31.6 ± 0.9 Å and now 32.09 ± 0.03 Å. Distance and end-to-end constraints used to stretch bonds (up to 5.1 Å) and no longer do (at most 4.04 Å, as unconstrained). Lower `force_constant` (or set `tolerance`) for a spread around the target: `force_constant=0.1` gave 28.3 ± 1.3 Å and now gives 29.2 ± 2.2 Å for that Rg target.

#### `HelicityConstraint` weights each pair by the inverse of its helical distance

- **Date:** November 24th 2026
- **What:** The helix loss is the weighted mean over the region's pairs.
- **Why:** The weights were computed but never used, so the loss was dominated by the few longest distances in the region.
- **How:** The weights are applied.
- **Consequences:** Part of why helical regions now come out helix-sized in the maps.

#### DDPM does not guide where there is no usable clean estimate

- **Date:** November 24th 2026
- **What:** DDPM skips guidance at the handful of timesteps at the very start of sampling where sqrt(alpha_bar) < 0.01.
- **Why:** There is no meaningful estimate of the clean latents there to evaluate a loss on.
- **How:** Those timesteps are left unguided.
- **Consequences:** Little practical change: guidance had a weight of about zero there already.

#### Guidance no longer depends on batch size

- **Date:** October 10th 2026
- **What:** Each conformer gets the gradient of its own loss (`starling/inference/constraints.py`).
- **Why:** Guidance used the gradient of the batch-mean loss, so each conformer's push scaled as 1/batch_size, and remainder or top-up batches were guided more strongly.
- **How:** The per-conformer gradient is scaled so that guidance at the default batch size of 100 is unchanged (each conformer's step is still scaled by its loss relative to the batch mean, capped at 2). A list of constraints is combined into a `MultiConstraint`, which applies its own schedule (cosine by default) and warns if any of its constraints set a different one.
- **Consequences:** The same constraint gives the same guidance whatever the batch size. `schedule=None` now means a constant weight, and unknown schedules or out-of-range residue indices raise.

### Reproducibility

#### Importing STARLING no longer switches the whole process to TF32, and SMACOF always runs at full precision

- **Date:** October 10th 2026
- **What:** TF32 is confined to the model calls that want it (`starling/models/`, `starling/structure/coordinates.py`).
- **Why:** `diffusion.py` and `vae.py` called `torch.set_float32_matmul_precision("high")` at import, so after the first `generate()` every float32 matmul in the caller's process ran in TF32 on Ampere and newer GPUs, including SMACOF reconstruction. About a third of conformations rebuilt from saved distance maps in a fresh process then came out different (by up to 0.28 nm).
- **How:** The diffusion model and VAE run in TF32 only inside `starling.utilities.float32_matmul_precision`, which restores the caller's settings afterwards. SMACOF is pinned to full float32 precision whatever the caller has set. The training scripts set TF32 explicitly.
- **Consequences:** The same maps give the same structures in any process. Sampled distance maps stay bit-identical for a given seed from this change alone; structures from `generate()` change for some conformations. Quality is unchanged (mean stress and bond-length error agree to three decimals).

#### Relaxation no longer changes the distance maps

- **Date:** October 10th 2026
- **What:** Turning `relax` or `return_structures` on or off leaves the sampled maps alone (`starling/inference/generation.py`).
- **Why:** Langevin thermalization drew from PyTorch's global generator, so with a fixed seed, turning relaxation or structures on changed the maps sampled for every later sequence (by up to 15 Angstroms).
- **How:** Relaxation draws from its own seeds, derived from `seed` (or `torch.initial_seed()`).
- **Consequences:** Relaxed structures stay reproducible, and distance maps do not depend on whether structures were made.

#### Constraint-guided sampling is reproducible

- **Date:** October 10th 2026
- **What:** Identically seeded guided runs give identical results (`starling/inference/constraints.py`).
- **Why:** Guidance backpropagates through the VAE decoder, where cuDNN's default backward algorithms are non-deterministic, so identically seeded guided runs differed by up to 12 Angstroms.
- **How:** cuDNN runs deterministically during guidance (`starling.utilities.deterministic_cudnn`).
- **Consequences:** No measurable cost. Guided maps differ from earlier releases.

### 3D reconstruction and relaxation

#### Reconstruction crashes

- **Date:** October 2nd 2026 (the first two); October 10th 2026 (the rest)
- **What:** Five failures in rebuilding structures from maps were fixed (`starling/structure/coordinates.py`, `starling/minimizer/relax.py`).
- **Why:** Reconstruction failed when batches converged at different iterations; float64 distance maps crashed it; maps containing NaN or inf made CUDA's eigensolver fail for the whole batch with a misleading error, while the CPU silently returned NaN coordinates; SMACOF assumed CUDA when no device was given; and `relax_ensemble(device=..., batch_size=...)` did not apply them to building the MDS structures.
- **How:** Stress histories keep their documented width, so independently converged batches concatenate. NumPy and Torch inputs are converted to the solver's float32 dtype per batch. NaN or inf maps raise a `ValueError` naming the frames. SMACOF picks a device when none is given. `relax_ensemble()` passes its device and batch size through.
- **Consequences:** Bad input fails loudly and names the frames; good input no longer crashes.

#### Relaxation preserves result dtypes and rejects invalid controls

- **Date:** October 3rd 2026
- **What:** Energies keep their documented NumPy float64 output type while device calculations stay float32 (`starling/minimizer`).
- **Why:** Energies are documented as NumPy float64, and invalid settings were reaching the force evaluation.
- **How:** Results are converted at the boundary. Non-finite controls and invalid step counts are rejected before any force is evaluated.
- **Consequences:** Callers see the same types as before, and bad settings fail early.

#### Ensembles retain ionic strength for later relaxation

- **Date:** October 3rd 2026
- **What:** Generated and saved ensembles record their ionic strength (`starling/structure/ensemble.py`, `starling/minimizer/relax.py`).
- **Why:** Relaxing an ensemble after the fact had no way to know the ionic strength it was generated at.
- **How:** Later relaxation uses an explicit override, then the recorded value, then 150 mM for legacy files without this metadata.
- **Consequences:** Zero ionic strength is preserved rather than treated as missing.

#### `Ensemble.check_for_errors(remove_errors=True)` keeps relaxed structures

- **Date:** October 10th 2026
- **What:** Bad frames are sliced out of the existing trajectory.
- **Why:** It used to rebuild (or drop) the structures, discarding Mpipi-GG relaxation.
- **How:** The frames to remove are matched one to one with the trajectory. `rebuild_trajectory=True` rebuilds from the maps instead.
- **Consequences:** Relaxed and user-supplied coordinates survive error removal. A trajectory without one frame per distance map raises a `ValueError` before anything changes.

### GPU memory and devices

#### GPU memory

- **Date:** October 10th 2026
- **What:** Generation uses far less GPU memory, and only on the device asked for (`starling/inference/`, `starling/samplers/`).
- **Why:** The whole Lightning checkpoint (including about 1 GB of optimizer state) was loaded onto the GPU, and the diffusion model kept a training-only copy of the VAE. `generate(device="cpu")` started CUDA and reserved memory on GPU 0, and `cuda:1` put memory on GPU 0. At the default batch size of 100, unconstrained sampling needed 9 GB, and any constraint ran a 16 GB GPU out of memory.
- **How:** Checkpoints are loaded on the CPU and then moved, and the training-only VAE copy is dropped at inference. The VAE decodes `configs.VAE_DECODE_CHUNK_SIZE` (16) conformations at a time, during sampling and at every constraint-guided step. `ensemble_encoder()` no longer builds an autograd graph (about 4.5x its memory), and the padded-query attention mask is no longer expanded to full size. Switching weights or device releases the loaded models before the new pair loads.
- **Consequences:** Sampling and guidance no longer decode the whole batch at once. Decoding in chunks changes maps only by TF32-convolution rounding, since cuDNN picks different algorithms for different chunk sizes (at most 0.03 Angstroms, mean 0.003, at the default batch size).

#### Model caching respects checkpoint paths and device

- **Date:** October 3rd 2026
- **What:** Asking for different checkpoints or a different device reloads the cached model pair (`starling/inference/model_loading.py`).
- **Why:** The single cached pair was silently reused even when it was the wrong one.
- **How:** A request for different checkpoints or a different device reloads the pair.
- **Consequences:** Custom weights and device changes take effect within one process.

#### Smaller device fixes

- **Date:** October 10th 2026
- **What:** A numpy float64 ionic strength (for example from `np.linspace`) no longer crashes sampling; DDIM no longer synchronizes with the GPU every step; per-residue `sequence_encoder()` embeddings no longer save or hold the whole padded batch.
- **Why:** A dtype mismatch on the first; needless work and memory on the other two.
- **How:** The value is converted on the way in; the per-step synchronization and the padded copies were removed.
- **Consequences:** Ionic-strength scans written with NumPy work, and long encoder runs use less memory.

### Installation and startup

#### `starling` failed on every fresh install with `ModuleNotFoundError: No module named 'psutil'`

- **Date:** August 21st 2026 (unused import removed); October 3rd 2026 (startup no longer loads the training stack)
- **What:** The command line starts in a clean environment (`starling/scripts/starling_main_cli.py`, `starling/inference/model_loading.py`, `starling/samplers`).
- **Why:** The CLI module carried a module-scope `import psutil`, but `psutil` was never a declared dependency and the name was never used. Developers did not see this because `psutil` is commonly present as a transitive dependency.
- **How:** The unused import was removed. Lightning model imports are now deferred until checkpoint loading, so CLI help and the ensemble utilities no longer import optional text-metric dependencies or need `psutil` at startup.
- **Consequences:** Checkpoint loading and sampler equations are unchanged. `starling/tests/test_entry_point_imports.py` parses `[project.scripts]` and asserts that every console entry point imports only modules provided by the declared dependencies (or by an entry point's documented extra), with a specific regression test for `psutil`, so a missing dependency fails in CI rather than on a new user's first run.

#### Training commands failed on a fresh install

- **Date:** August 17th 2026 (stale import); August 21st 2026 (`train` extra)
- **What:** `starling-vae-train` and `starling-ddpm-train` start (`pyproject.toml`, `starling/training/diffusion_train.py`).
- **Why:** Both import `hydra`, `omegaconf` and `wandb` at module scope, none of which were declared anywhere. `starling-ddpm-train` also carried a stale `import starling.data.ddpm_loader`, a module that no longer exists (only `ddpm_loader_tar` does), so it raised `ModuleNotFoundError` before doing anything.
- **How:** The three packages are declared in a new `train` optional-dependency group rather than as hard requirements, since they are not needed to generate ensembles. The stale import, whose alias was never referenced, was removed.
- **Consequences:** Install the training tools with `pip install "idptools-starling[train]"`.

#### Locally placed model weights were ignored

- **Date:** August 21st 2026
- **What:** Weights placed in `~/.starling_weights` are found (`starling/configs.py`, `starling/inference/model_loading.py`).
- **Why:** `DEFAULT_ENCODER_WEIGHTS_PATH` and `DEFAULT_DDPM_WEIGHTS_PATH` were computed twice: first as paths inside `DEFAULT_MODEL_DIR`, then immediately overwritten with the GitHub release URLs. `ModelManager.load_models` then keyed its cache lookup on the URL, checking only `$TORCH_HOME/hub/checkpoints/<basename>` and downloading if that exact file was absent. This broke offline and air-gapped installs.
- **How:** Weight resolution lives in `configs.resolve_weights_path()`, which searches `~/.starling_weights/` first and the torch hub cache second.
- **Consequences:** STARLING only downloads when the file is missing from both places.

#### User config overrides every setting

- **Date:** October 10th 2026
- **What:** A user config file can override any setting, including weight paths and the search directory (`starling/configs.py`).
- **Why:** Those overrides used to be silently ignored.
- **How:** Settings derived from an overridden one are rebuilt, and unknown keys warn. `STARLING_*` environment variables still take precedence.
- **Consequences:** Custom weight paths (`encoder_path`, `ddpm_path`) can also be `pathlib.Path` objects; they used to crash while the weights were resolved.

### Inputs and outputs

#### `generate()` checks its inputs before loading the models

- **Date:** October 10th 2026
- **What:** Bad input fails immediately, before any model is loaded.
- **Why:** Errors surfaced late, after the models had loaded, or not at all.
- **How:** Empty input or only over-length sequences, invalid ionic strength, non-constraint `constraint` arguments, and PLMS with too few steps all raise up front, as do malformed .tsv lines (naming the line), FASTA records left empty after cleaning, and path inputs without a .fasta, .tsv or .in extension.
- **Consequences:** `invalid_sequence_action="remove"` names every sequence it removes. Blank lines in .tsv files are skipped, tuples and paths are accepted, and empty sequences are rejected.

#### Output files no longer overwrite each other

- **Date:** October 10th 2026
- **What:** Each sequence is saved to its own file (`starling/inference/generation.py`).
- **Why:** Sequence names that differ only after a dot (for example `NP_000537.3` and `NP_000537.4`) were saved to the same `.starling` file.
- **How:** The full name, dots included, is used as the file name.
- **Consequences:** When an output directory is given, names containing a path separator are rejected before sampling.

#### Save-only generation returns `None`, and the verbose summary no longer reads a deleted variable

- **Date:** October 3rd 2026 (return value); August 21st 2026 (verbose summary)
- **What:** `generate(return_data=False)` returns `None` (`starling/frontend/ensemble_generation.py`), and the verbose per-sequence summary works in that path (`starling/inference/generation.py`).
- **Why:** The function returned an empty dictionary, against its documented contract. The summary computed `n_conformers = len(sym_distance_maps)`, reading a variable that is deleted in the `return_data=False` cleanup path.
- **How:** The return value follows the documentation, and the count is captured before the ensemble is built and freed.
- **Consequences:** Ensemble files are still saved normally.

#### Converters

- **Date:** October 10th 2026
- **What:** Fixes across the conversion commands.
- **Why:** Several options did not do what their names said, or did nothing.
- **How:** `starling2starling --remove-errors` works without `--error-check` and writes `fixed_<name>.starling` into the output directory, and reports how many conformers it removed and where it wrote them. `xtc2starling` keeps the coordinates. `numpy2starling` checks frame counts. `starling2sequence` lost its unused `-o`. `starling-pretokenize` refuses clashing output names, and positional FASTA files combined with `--sequences` (the positional files used to be silently ignored).
- **Consequences:** Scripts that passed `-o` to `starling2sequence` need it removed.

#### Smaller generation fixes

- **Date:** October 10th 2026
- **What:** A set of small corrections.
- **Why:** Each was a case where the code did not do what its interface said.
- **How:** `sequence_encoder(bucket=True)` buckets for real; `ensemble_encoder` accepts float64 maps; `set_compilation_options(options=...)` works (setting `options` or `mode` replaces the other, and passing both raises); `StericClashConstraint` handles sequences of two residues or fewer; metadata records the weights actually loaded; `torch.hub` `pretrained=False` raises. The "Applying constraints" progress bar appears only when per-step bars are on and the constraint is verbose, on its own row. `generate(verbose=True)` reports the sampler's actual number of denoising steps (and one combined time with `remove_errors=True`). `starling_viz` no longer imports `sparrow`, which STARLING does not depend on, and `plot_protein_arcs(contacts=True)` draws arcs when every contact score is equal instead of returning without drawing.
- **Consequences:** No change for code that was already working.

### Ensemble analysis

#### Kirkwood-Riseman hydrodynamic radius corrected

- **Date:** October 10th 2026
- **What:** `hydrodynamic_radius(mode='kr')` uses the textbook 1/Rh = (1/N^2) sum_{i!=j} 1/r_ij (Kirkwood & Riseman 1948), matching soursop 2.0.6 onwards (`starling/structure/ensemble.py`).
- **Why:** The previous expression gave values smaller than the textbook one by a factor of (N-1)/N.
- **How:** The normalization was corrected, and Rh is computed per conformation with NumPy rather than by collecting every 1/r_ij of every frame in Python lists.
- **Consequences:** Kirkwood-Riseman values are larger than before by N/(N-1) (about 1% at 100 residues, 5% at 20). Nygaard-mode Rh now raises for chains too short for its empirical fit instead of returning negative values.

#### `Ensemble` caches and input checks

- **Date:** October 10th 2026
- **What:** Several small faults in `Ensemble` were fixed (`starling/structure/`).
- **Why:** Cached results could be stale or changed by the caller, and bad input was accepted.
- **How:** The Rh cache accounts for the Nygaard parameters; Rg and Rh return copies; `local_radius_of_gyration`, `rij` and the constructor validate their inputs (maps must be symmetric with a zero diagonal); `reweight_bme` recomputes when its inputs change and never caches a failed fit; the deprecated SciPy `disp` option is gone.
- **Consequences:** Constructing an `Ensemble` from maps that hold only one triangle raises; use `starling.utilities.symmetrize_distance_maps()` first.

#### BME theta scans

- **Date:** October 10th 2026
- **What:** Theta grids are validated and failed fits are reported (`starling/structure/bme_utils.py`, `ensemble.py`). The new `build_theta_grid()` turns a `theta_range` into the grid that `theta_scan`, `BME.scan_theta` and `Ensemble.reweight_bme` scan, and `reweight_bme(verbose=True)` reports that grid.
- **Why:** The NaN chi-squared of a failed fit used to make the knee finder silently return the first theta, and a failed fit gave no sign that its weights were just the initial weights.
- **How:** A tuple needs two finite, positive endpoints (now also with `log_scale=False`), a list or array is an explicit grid of at least two finite, positive values, and any other type raises a `TypeError`. A failed `reweight_bme()` fit warns. A scan ignores failed fits when choosing theta, warns with the theta values whose fits failed, and raises if every fit failed.
- **Consequences:** `BMEResult.kl_divergence` is NaN rather than inf for a failed fit, `ThetaScanResult.print_summary(n_show)` prints its table again (it was commented out), and plots label phi as the effective fraction of frames rather than N_eff.

### Search

#### Search sequence filters are stricter

- **Date:** October 10th 2026
- **What:** Filter arguments are checked and thresholds are inclusive (`starling/search/`).
- **Why:** `exclude_exact` and `sequence_identity_max` were silently ignored when given without `query_sequences`.
- **How:** `SearchEngine.search()` raises in that case, or if `query_sequences` does not have one sequence per query.
- **Consequences:** `--sequence-identity-max` is inclusive, so a hit at exactly the threshold is kept, as `--max-cosine-similarity` already did.

#### Search correctness

- **Date:** October 10th 2026
- **What:** Fixes across `starling/search/` and `starling-search`.
- **Why:** Queries were dropped, the wrong metric or settings could be used, and index builds could fail late or record the wrong thing.
- **How:** Repeated `--seq` keeps every query; the index's own metric is used (a mismatch raises); length-gated searches use the index's nprobe; distance and similarity thresholds are applied to the exact rerank scores; queries and candidates are reranked at the same ionic strength; duplicate shards and bad token files fail before training; tokens files follow the shard regex; GPU and device are auto-detected. When building an index, `--use-gpu` without a GPU build of FAISS raises up front, a failed sequence-store build removes its temporary database (`SequenceStore.close_discard()`), and `IndexBuilder.validate_tokens()` checks a tokens directory without building anything. `IndexBuilder.sample_vectors` no longer reseeds the global `random` module, and its trim step is seeded. `save_index` no longer swallows GPU-to-CPU conversion errors, and index building no longer deep-copies CPU indexes (pass `on_gpu=False` when calling `save_index` directly).
- **Consequences:** `--rerank-ionic-strength` now defaults to `--ionic-strength` rather than 150 mM. Manifests record `"opq": null` for indexes built without OPQ (they used to claim OPQ regardless). On macOS, `starling.search` sets `KMP_DUPLICATE_LIB_OK` and `OMP_NUM_THREADS=1` before importing FAISS, whose OpenMP runtime otherwise crashes alongside PyTorch's.

### Models, data and training

#### Padded attention masks only keys

- **Date:** October 10th 2026
- **What:** The attention mask for padded sequences was corrected (`starling/models/attention.py`).
- **Why:** On torch versions before 2.5 the old mask produced NaNs from padded sequences.
- **How:** Only keys are masked.
- **Consequences:** Outputs are unchanged on current torch.

#### Models and data

- **Date:** October 10th 2026
- **What:** Fixes in the model definitions and data handling.
- **Why:** Several settings did not do what they said, and some inputs were silently mishandled.
- **How:** The DiT LayerNorms' eps of 512, which the released weights were trained with, is now explicit (it came from a positional-argument slip that set eps to `context_dim`, 512 in the released model; it is now 512 whatever `context_dim` is). Linear and sigmoid schedules are float32; diffusion warmup is no longer zero below 100 epochs; fine-tuning keeps the checkpoint's latent scaling factor; `norm="rms"` works. The tokenizer rejects "0", and non-ASCII characters raise a `KeyError` like any other unknown residue. In `data_wrangler`, `one_hot_encode` pads sequences of different lengths, `MaxPad` raises for a map larger than its target (it returned it unpadded), and `load_hdf5_compressed` raises for an out-of-range frame (it returned every frame).
- **Consequences:** The released weights behave exactly as before, and now do so whatever `context_dim` is set to.

#### Training on GPUs

- **Date:** October 10th 2026
- **What:** Fixes for mixed precision and multi-GPU training (`starling/models/`, `starling/training/`).
- **Why:** Under bf16 mixed precision, on-the-fly VAE latents (and so their noise) were bf16, unlike precomputed latents. Checkpoints were loaded onto GPU 0 by every DDP rank.
- **How:** On-the-fly latents are encoded in float32. Checkpoints (the inner VAE, and fine-tuning) are loaded on the CPU. Ionic-strength dropout no longer synchronizes every step. Deterministic posteriors return KL/NLL zeros on the right device.
- **Consequences:** Training with on-the-fly and precomputed latents now sees the same precision, and DDP no longer piles copies onto GPU 0.

#### Training and evaluation

- **Date:** October 10th 2026
- **What:** Fixes to the training and evaluation loops.
- **Why:** Validation saw a fraction of its data, evaluation was noisy, and several configurations crashed or were ignored.
- **How:** Diffusion validation reads every shard once (it read about 1/workers^2 of them). VAE evaluation decodes the posterior mean rather than a random draw. Latent extraction no longer drops partial batches. Loaders work with `num_workers=0`. An explicit `train_size` or `val_size` is no longer overwritten from `metadata.json`. Batches per epoch come from Lightning's world size, so `trainer.cuda: -1` and device lists work (they gave a negative count or a `TypeError`). Diffusion training works with sequence encoders whose `embed_dim` is not 512. The VAE's KLD schedule no longer divides by zero at the default `KLD_warmup_fraction: 0` (zero warmup now means full weight from the start).
- **Consequences:** `dataloader.type: h5`, which had no working loader, raises a clear error, and unknown `KLD_scheduler_type` values raise when the model is built. Validation losses from earlier versions were computed on a small part of the validation set.

#### Devtools

- **Date:** October 10th 2026
- **What:** Fixes to the development scripts.
- **Why:** Errors were skipped over and results lost.
- **How:** Latent extraction stops on an encoding error instead of skipping the file (after a CUDA error every later file was silently skipped too). Weighted-stress calibration also turns off TF32 for convolutions, and records both flags. Weighted-stress fitting rejects sequences shorter than 8 residues, whose long-range plateau fit silently came out NaN. `vae_test.py` keeps each worker's final partial batch and writes its final statistics (it only saved every 100 batches, so the last ones were lost). The devtools scripts load checkpoints on the CPU.
- **Consequences:** Calibration and evaluation runs are complete and reproducible.

### Earlier edge-case fixes

#### Generation and search edge cases

- **Date:** October 4th 2026
- **What:** Invalid maps and stale ensemble state are handled safely; constraint guidance and encoder batching preserve their intended axes. Search aligns features with token records, keeps a larger rerank candidate pool, and reports consistent L2 scores.
- **Why:** Edge cases found in review.
- **How:** Not recorded in more detail when the change was made.
- **Consequences:** Corrected behaviour in each of those cases.

#### Training and utility behaviour

- **Date:** October 4th 2026
- **What:** The sigmoid schedule and min-SNR weighting are valid, BME honours an explicit theta, repeated search hits export correctly, and CLI flags match their names. Converter output paths, VAE evaluation batching and mode, training dependencies, and external-ensemble weight provenance are also corrected.
- **Why:** Edge cases found in review.
- **How:** Not recorded in more detail when the change was made.
- **Consequences:** Corrected behaviour in each of those cases.

# Before STARLING 3.0.0

These are the entries for releases up to 2.0.2, as they were written at the time.

## June 3rd 2026

### Bug Fixes

- **`check_distance_map_for_error`: fix incorrect physical-distance bound** (`starling/utilities.py`).
  The previous implementation collapsed every sequence separation onto a single global threshold (`4.5 * ij_abs`) and only checked separations 1–4, so short-range unphysical distances (e.g. a sequence-adjacent pair several-fold too far apart) were never caught, and the threshold could falsely flag valid long-range pairs depending on `min_separation`. The check now applies a per-pair bound — two residues separated by `|i - j|` positions can be at most `|i - j| * max_bond_length` apart (a fully extended chain) — across all pairs by default. This is a hard physical maximum, so it never produces false positives. `Ensemble.check_for_errors` now scans every residue pair (`max_separation=None`).

### New

- **`max_bond_length` parameter on `check_distance_map_for_error`** (`starling/utilities.py`).
  Replaces the hard-coded bond length. Default is `4.81` Å (the 3.81 Å Mpipi bond length plus a +1 Å per-bond error margin). Added a square-matrix guard and a `max_separation=None` option to check all residue pairs.

- **`Ensemble.check_for_errors_trajectory()`** (`starling/structure/ensemble.py`).
  New method that mirrors `Ensemble.check_for_errors` but inspects the reconstructed 3D ensemble (the SMACOF/`SSProtein` trajectory) rather than the raw STARLING distance maps. It derives per-frame CA–CA distance maps from the trajectory and flags frames with physically impossible inter-residue distances — useful for catching reconstruction artefacts. When `remove_errors=True`, flagged frames are removed from both the trajectory and the distance maps (which stay in sync), and cached Rg/Rh values are invalidated. Raises `RuntimeError` if no trajectory is associated with the ensemble.

- **`--remove-errors` flag for `starling2xtc` and `starling2pdb`** (`starling/scripts/starling_converter.py`).
  When set, the reconstructed trajectory is scanned with `check_for_errors_trajectory(remove_errors=True)` and erroneous frames are removed *before* the XTC/PDB trajectory is written to disk.

### Documentation

- Documented the `--remove-errors` flag for the conversion utilities in `docs/usage/cli.rst`.
- Added `check_for_errors_trajectory` to the `Ensemble` autosummary stub.

### Build / Packaging

- **Fixed setuptools deprecation warnings on `uv build`** (`pyproject.toml`).
  Migrated the license metadata to the PEP 639 format: `license = { text = "MIT" }` is now the SPDX string `license = "MIT"`, added `license-files = ["LICENSE"]`, and removed the deprecated `License :: OSI Approved :: MIT License` classifier. Bumped `build-system.requires` from `setuptools>=61.0` to `setuptools>=77.0` (the minimum version supporting the SPDX license expression and `license-files` key).


## April 15th 2026

### Bug Fixes

- **`DDPMSampler`: fix `AttributeError` on initialization** (`starling/samplers/ddpm_sampler.py`).
  `self.device` was referenced before assignment when constructing the `ionic_strength` tensor. Moved `self.device = ddpm_model.device` before its first use.

- **`PLMSSampler`: fix NumPy 2.0 deprecation warning** (`starling/samplers/plms_sampler.py`).
  `alphacums[ddim_timesteps]` returned a torch tensor that was mixed with NumPy arithmetic, triggering `__array_wrap__` deprecation warnings under NumPy 2.0. Wrapped the result with `np.asarray()` to keep all computation in pure NumPy.

- **`test_starling.py`: fix `FileNotFoundError` in `save_trajectory` calls**.
  Tests passed `'outdata/test.pdb'` as the filename prefix, causing `save_trajectory` to append `.pdb` again (`test.pdb.pdb`). Changed all prefixes to `'outdata/test'`.

- **`test_starling.py`: remove duplicate `test_ensemble_generation` function**.
  Two functions with the same name existed; Python silently shadowed the first. Removed the duplicate, keeping the more complete version that includes the `save_trajectory` check.

- **`test_starling.py`: fix relative `outdata/` paths breaking when CWD ≠ tests dir**.
  All `'outdata/...'` paths were relative to CWD, so tests failed when run from the project root. Resolved paths relative to `__file__` via `_OUTDATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outdata")`.

- **`test_sequence_encoder_backend.py`: add missing `aggregate=False`** to four tests (`test_sequence_encoder_backend_basic`, `_remainder_batch`, `_saves_files`, `_pretokenized`).
  Tests asserted per-residue embedding shapes `(L, D)` but relied on the default `aggregate=True`, which collapses output to `(D,)`.

### New

- **Comprehensive ensemble generation test suite** (`starling/tests/test_ensemble_generation.py`).
  148 tests covering input handling, `generate()` parameter validation, `Ensemble` construction/properties/serialization, constraint classes (`Bond`, `StericClash`, `Distance`, `Rg`, `Re`, `Helicity`, `Multi`), distance map symmetrization, config defaults, and integration tests (marked `@pytest.mark.slow`).

- **Dockerfile and Docker instructions** (`docker/Dockerfile`, `docker/readme.md`).
  Added a multi-stage Docker build for creating a self-contained STARLING image based on `nvidia/cuda:12.4.1-runtime-ubuntu22.04` with Python 3.11. The builder stage installs PyTorch (CUDA 12.4), STARLING, and pre-downloads model weights and FAISS search artifacts. The runtime stage copies only the venv, cached weights, and search artifacts into a slim image. The entrypoint is the `starling` CLI. Includes a companion `docker/readme.md` with build, run, and GPU usage instructions.

### Documentation

- Updated `README.md` with expanded content (+785/−206 lines).
- Updated Sphinx configuration (`docs/conf.py`) and restructured API docs (`docs/api.rst`).
- Revised user-facing documentation pages: installation, ensemble generation, ensemble analysis, CLI usage, search, sequence encoder, and possible issues.
- Refreshed autosummary stubs across all public modules (constraints, BME, search, tokenizer, model loading, etc.).
- Removed obsolete BME autosummary stubs (`BMEResult`, `ExperimentalObservable`, `diagnose_bme_result`, `print_bme_diagnostics`) following refactor into `bme_utils`.
- Added new autosummary stubs for newly exposed modules and classes.

### Code Quality

- **Cleaned up `pyproject.toml`**: removed `pytest`, `jupyter`, and `ipython` from runtime dependencies (pytest belongs in test extras; jupyter/ipython aren't needed at runtime); removed deprecated `pytest-runner`; removed commented-out dependency lines; populated `[project.urls]` with GitHub and ReadTheDocs links; trimmed verbose setuptools comments; registered custom pytest marks (`slow`, `integration`) and added a `filterwarnings` entry for torch deprecation warnings; updated `requires-python` from `>=3.8` to `>=3.10`.

- Fixed NumPy-style docstrings across multiple modules to comply with Sphinx/numpydoc parsing (`starling/__init__.py`, `starling/frontend/ensemble_generation.py`, `starling/samplers/plms_sampler.py`, `starling/search/store.py`, `starling/structure/bme.py`, `starling/structure/bme_utils.py`, `starling/structure/coordinates.py`, `starling/structure/ensemble.py`, `starling/utilities.py`).
- Added missing one-line docstrings to `training_step` and `validation_step` in `starling/models/diffusion.py` and `starling/models/continuous_diffusion.py`.
