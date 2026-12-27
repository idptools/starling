"""
Demo: a folded domain from a PDB file, with disordered tails generated around it.

Ubiquitin (PDB 1UBQ, 76 residues; its C-alpha atoms are in 1ubq_ca.pdb next
to this script) is given a 32-residue N-terminal tail and a 40-residue
C-terminal tail. The same sequence is generated twice, without and with a
StructureConstraint, and the two ensembles are compared:

* how close the domain's distances are to the crystal structure's, in the
  distance maps and in the 3D structures;
* whether the chain is intact (bond lengths) and the tails stay out of the
  domain.

StructureConstraint is EXPERIMENTAL. This demo checks that the domain keeps
its shape and the chain stays intact; it does not check how the tails
interact with the domain, which has not been validated.

Run it from anywhere:

    python structure_demo.py                      # 100 conformations
    python structure_demo.py --conformations 16   # a quick look

The tails can be swapped for any sequences, and every residue of the folded
domain can be recoded as one residue type (the domain keeps its shape from
the PDB file; only what the tails "see" it as being made of changes):

    python structure_demo.py --n-terminal GSGSGSGSGSGSGSGSGSGS --c-terminal ""
    python structure_demo.py --domain-residue Y   # an all-tyrosine ubiquitin

Everything it writes goes into output/ next to this script (which git
ignores): structure_demo.pdf and .png, the summary printed to the screen as
summary.txt, and the constrained ensemble as ubiquitin_tails.pdb and .xtc.
With the default 100 conformations it takes about five minutes on an
M-series Mac, nearly all of it guidance for the constrained ensemble.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from starling import configs, generate
from starling.inference.constraints import StructureConstraint
from starling.structure.ensemble import Ensemble
from starling.structure.rigid_groups import RigidGroup, disordered_region_labels, left_handed_frames
from starling.structure.template import StructureTemplate, structure_template_from_pdb

# text stays editable in Illustrator
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Arial"

DEMO_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_PDB = DEMO_DIRECTORY / "1ubq_ca.pdb"
DEFAULT_OUTPUT_DIRECTORY = DEMO_DIRECTORY / "output"

# disordered tails added to ubiquitin unless others are given: glycine/serine-rich
# with a few charges
DEFAULT_N_TERMINAL_TAIL = "MSDNGSEQKPSGRDEGSSPKTEESGSGNQAPS"
DEFAULT_C_TERMINAL_TAIL = "GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG"

DEFAULT_CONFORMATIONS = 100
DEFAULT_SEED = 2026

# Mpipi-GG bond length, and how far from it a bond has to be to count as broken
BOND_LENGTH_A = 3.81
BROKEN_BOND_DEVIATION_A = 1.0

# a tail residue closer than this to a domain residue counts as overlapping it
OVERLAP_DISTANCE_A = 4.0

# residues this close in sequence to a domain residue are its bonded neighbours
# (3.8 A away) and their neighbours, so they are left out of the overlap count
OVERLAP_MIN_SEPARATION = 3

NM_TO_ANGSTROM = 10.0

# xmgrace colours
BLACK, RED, BLUE = "black", "red", "blue"


def recode_folded_residues(template: StructureTemplate, residue: str) -> StructureTemplate:
    """
    Make every folded residue of a template one residue type.

    Only the sequence changes: the folded residues keep their coordinates,
    so the domain has the same shape but is made of a single kind of bead.
    The disordered residues are left as they are.

    Parameters
    ----------
    template : StructureTemplate
        The full sequence and the rigid groups (folded domains) in it.
    residue : str
        One-letter code of the amino acid to recode the folded residues as,
        one of the 20 canonical ones in upper case.

    Returns
    -------
    StructureTemplate
        A new template with the same rigid groups and residue numbers, in
        which every residue of a rigid group is ``residue``.

    Raises
    ------
    ValueError
        If ``residue`` is not a single canonical amino acid.
    """
    if len(residue) != 1 or residue not in configs.VALID_AA:
        raise ValueError(
            f"the folded residues can be recoded as one of {configs.VALID_AA} (one upper-case letter), got {residue!r}"
        )
    letters = list(template.sequence)
    for index in template.structured_residues():
        letters[index] = residue
    return StructureTemplate("".join(letters), template.rigid_groups, template.residue_numbers)


def build_constraint(
    pdb_path: Path, n_terminal: str, c_terminal: str, domain_residue: str | None = None
) -> StructureConstraint:
    """
    Build the constraint: the folded domain from a PDB file plus disordered tails.

    Parameters
    ----------
    pdb_path : Path
        PDB file holding the folded domain (a single chain; only its
        C-alpha atoms are read).
    n_terminal : str
        Sequence of the disordered tail before the domain. "" for no tail.
    c_terminal : str
        Sequence of the disordered tail after the domain. "" for no tail.
    domain_residue : str, optional
        If given, every residue of the folded domain is recoded as this
        amino acid (one-letter code); see recode_folded_residues(). Default
        None, which keeps the domain's sequence from the PDB file.

    Returns
    -------
    StructureConstraint
        The constraint. Its ``sequence`` is the full sequence to generate:
        tail + domain + tail.

    Raises
    ------
    ValueError
        If neither tail has any residues (there would be nothing to
        generate), or a sequence holds anything but canonical amino acids.
    """
    if not n_terminal and not c_terminal:
        raise ValueError("give at least one disordered tail; with neither there is nothing to generate")
    template = structure_template_from_pdb(pdb_path, n_terminal=n_terminal, c_terminal=c_terminal)
    if domain_residue is not None:
        template = recode_folded_residues(template, domain_residue)
    return StructureConstraint(template, verbose=False)


def distance_maps(coordinates: np.ndarray) -> np.ndarray:
    """
    Pairwise distance maps of a set of conformations.

    Parameters
    ----------
    coordinates : np.ndarray
        Coordinates in Angstroms, shape (n_frames, n_residues, 3).

    Returns
    -------
    np.ndarray
        Distances in Angstroms, shape (n_frames, n_residues, n_residues).
    """
    return np.asarray(np.linalg.norm(coordinates[:, :, None] - coordinates[:, None], axis=-1))


def superimpose_on_domain(coordinates: np.ndarray, group: RigidGroup) -> np.ndarray:
    """
    Move every conformation so that its domain lies on the PDB coordinates.

    Each conformation is rotated and translated as a whole by the best fit
    (Kabsch, W. (1976) Acta Cryst. A32, 922-923) of its domain residues to
    the domain's known coordinates.

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    group : RigidGroup
        The domain: its residue indices and known coordinates.

    Returns
    -------
    np.ndarray
        The superimposed conformations, in the frame of the PDB coordinates
        with the domain's centroid at the origin, same shape as coordinates.
    """
    reference = group.coordinates - group.coordinates.mean(axis=0)
    superimposed = np.empty_like(coordinates)
    for frame, xyz in enumerate(coordinates):
        centred = xyz - xyz[group.indices].mean(axis=0)
        covariance = centred[group.indices].T @ reference
        left, _, right_transposed = np.linalg.svd(covariance)
        # flip the last axis if needed, so the fit is a rotation and not a reflection
        left[:, -1] *= np.sign(np.linalg.det(left @ right_transposed))
        superimposed[frame] = centred @ (left @ right_transposed)
    return superimposed


def describe_ensemble(label: str, ensemble: Ensemble, group: RigidGroup, seconds: float) -> tuple[list[str], dict]:
    """
    Measure how well an ensemble holds the domain and how intact its chains are.

    Parameters
    ----------
    label : str
        Name of the ensemble, for the summary.
    ensemble : Ensemble
        The ensemble, with 3D structures.
    group : RigidGroup
        The domain: its residue indices and known coordinates.
    seconds : float
        How long the ensemble took to generate, in seconds.

    Returns
    -------
    tuple
        [0] list of str: the lines of a readable summary.
        [1] dict: 'structure_maps' (distance maps of the 3D structures, in
            Angstroms), 'coordinates' (Angstroms) and 'bonds' (bond
            lengths in Angstroms, shape (n_frames, n_residues - 1)).
    """
    n_residues = len(ensemble.sequence)
    sampled_maps = ensemble.distance_maps()
    coordinates = ensemble.trajectory.traj.xyz.astype(np.float64) * NM_TO_ANGSTROM
    structure_maps = distance_maps(coordinates)

    # distances between domain residues, against the PDB's
    pairs = np.triu_indices(len(group), k=1)
    reference = group.reference_distances()[pairs]

    def domain_distance_rmsd(maps: np.ndarray) -> np.ndarray:
        block = maps[:, group.indices[:, None], group.indices[None, :]][:, pairs[0], pairs[1]]
        return np.asarray(np.sqrt(((block - reference) ** 2).mean(axis=1)))

    map_rmsd = domain_distance_rmsd(sampled_maps)
    structure_rmsd = domain_distance_rmsd(structure_maps)

    # C-alpha RMSD of the domain after superimposing it on the PDB coordinates
    superimposed = superimpose_on_domain(coordinates, group)
    centred_reference = group.coordinates - group.coordinates.mean(axis=0)
    calpha_rmsd = np.sqrt(((superimposed[:, group.indices] - centred_reference) ** 2).sum(axis=-1).mean(axis=-1))
    n_mirrored = int(left_handed_frames(coordinates, [group]).sum())

    bonds = np.linalg.norm(np.diff(coordinates, axis=1), axis=-1)
    broken = np.abs(bonds - BOND_LENGTH_A) > BROKEN_BOND_DEVIATION_A

    # how close the disordered residues come to the domain
    disordered = np.flatnonzero(disordered_region_labels([group], n_residues) > 0)
    tail_to_domain = structure_maps[:, disordered[:, None], group.indices[None, :]]
    separation = np.abs(disordered[:, None] - group.indices[None, :])
    tail_to_domain = np.where(separation >= OVERLAP_MIN_SEPARATION, tail_to_domain, np.inf)

    radius_of_gyration = ensemble.radius_of_gyration()
    lines = [
        f"{label} ({len(sampled_maps)} conformations, {seconds:.0f} s)",
        f"  domain distances vs PDB, distance maps : {map_rmsd.mean():6.2f} +/- {map_rmsd.std():.2f} A (RMSD)",
        f"  domain distances vs PDB, structures    : {structure_rmsd.mean():6.2f} +/- {structure_rmsd.std():.2f} A (RMSD)",
        f"  domain C-alpha RMSD to PDB             : {calpha_rmsd.mean():6.2f} +/- {calpha_rmsd.std():.2f} A "
        f"(max {calpha_rmsd.max():.2f})",
        f"  conformations with a mirrored domain   : {n_mirrored}",
        f"  bond lengths                           : {bonds.mean():6.2f} +/- {bonds.std():.2f} A "
        f"(range {bonds.min():.2f}-{bonds.max():.2f})",
        f"  bonds over {BROKEN_BOND_DEVIATION_A:.0f} A from {BOND_LENGTH_A} A            : {int(broken.sum())} of "
        f"{bonds.size}, in {int(broken.any(axis=1).sum())} conformation(s)",
        f"  closest tail residue to the domain     : {tail_to_domain.min():6.2f} A "
        f"({int((tail_to_domain < OVERLAP_DISTANCE_A).sum())} tail-domain pairs under {OVERLAP_DISTANCE_A:.0f} A)",
        f"  radius of gyration                     : {radius_of_gyration.mean():6.1f} +/- "
        f"{radius_of_gyration.std():.1f} A",
    ]
    return lines, {"structure_maps": structure_maps, "coordinates": coordinates, "bonds": bonds}


def plot_mean_maps(axis: Axes, unconstrained: dict, constrained: dict, group: RigidGroup) -> None:
    """
    Mean distance maps of the two ensembles' structures, one in each triangle.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    unconstrained, constrained : dict
        Measurements of the two ensembles from describe_ensemble().
    group : RigidGroup
        The domain, whose edges are marked with lines.
    """
    n_residues = unconstrained["structure_maps"].shape[1]
    above_diagonal = np.triu(np.ones((n_residues, n_residues), dtype=bool), k=1)
    combined = np.where(
        above_diagonal, unconstrained["structure_maps"].mean(axis=0), constrained["structure_maps"].mean(axis=0)
    )
    image = axis.imshow(combined, cmap="viridis", origin="upper")
    for edge in (group.indices[0] - 0.5, group.indices[-1] + 0.5):
        axis.axhline(edge, color=BLACK, linewidth=0.8)
        axis.axvline(edge, color=BLACK, linewidth=0.8)
    axis.set_xlabel("Residue")
    axis.set_ylabel("Residue")
    axis.text(0.97, 0.97, "unconstrained", transform=axis.transAxes, ha="right", va="top", color="white", fontsize=8)
    axis.text(
        0.03, 0.03, "with structure", transform=axis.transAxes, ha="left", va="bottom", color="white", fontsize=8
    )
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Mean distance in structures (Å)")


def plot_domain_distances(axis: Axes, unconstrained: dict, constrained: dict, group: RigidGroup) -> None:
    """
    Every pair of domain residues: its ensemble-mean distance against the PDB's.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    unconstrained, constrained : dict
        Measurements of the two ensembles from describe_ensemble().
    group : RigidGroup
        The domain: its residue indices and known coordinates.
    """
    pairs = np.triu_indices(len(group), k=1)
    reference = group.reference_distances()[pairs]
    largest = reference.max()
    for data, colour, label in ((unconstrained, RED, "unconstrained"), (constrained, BLACK, "with structure")):
        mean_map = data["structure_maps"].mean(axis=0)
        ensemble_mean = mean_map[group.indices[:, None], group.indices[None, :]][pairs]
        axis.plot(reference, ensemble_mean, ".", color=colour, markersize=2, label=label, rasterized=True)
        largest = max(largest, ensemble_mean.max())
    axis.plot([0, 1.05 * largest], [0, 1.05 * largest], color=BLACK, linewidth=0.8)
    axis.set_xlim(0, 1.05 * reference.max())
    axis.set_ylim(0, 1.05 * largest)
    axis.set_xlabel("Distance in PDB structure (Å)")
    axis.set_ylabel("Mean distance in ensemble (Å)")
    axis.legend(frameon=False, markerscale=5, loc="lower right", fontsize=8)


def plot_superimposed_conformations(axis: Axes, constrained: dict, group: RigidGroup) -> None:
    """
    The constrained conformations superimposed on the domain, seen down the z axis.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    constrained : dict
        Measurements of the constrained ensemble from describe_ensemble().
    group : RigidGroup
        The domain: its residue indices and known coordinates.
    """
    first, last = int(group.indices[0]), int(group.indices[-1])
    superimposed = superimpose_on_domain(constrained["coordinates"], group)
    n_residues = superimposed.shape[1]
    for xyz in superimposed:
        axis.plot(xyz[: first + 1, 0], xyz[: first + 1, 1], color=RED, linewidth=0.4, alpha=0.5)
        axis.plot(xyz[last:, 0], xyz[last:, 1], color=BLUE, linewidth=0.4, alpha=0.5)
    axis.plot(superimposed[0, first : last + 1, 0], superimposed[0, first : last + 1, 1], color=BLACK, linewidth=1.5)
    # the legend names only the tails the chain has
    if first > 0:
        axis.plot([], [], color=RED, label="N-terminal tail")
    if last < n_residues - 1:
        axis.plot([], [], color=BLUE, label="C-terminal tail")
    axis.plot([], [], color=BLACK, label="folded domain")
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("x (Å)")
    axis.set_ylabel("y (Å)")
    # the legend sits above the panel, clear of the conformations
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        columnspacing=1.0,
        handlelength=1.2,
    )


def plot_bond_lengths(axis: Axes, unconstrained: dict, constrained: dict) -> None:
    """
    Distributions of bond lengths in the two ensembles' structures.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    unconstrained, constrained : dict
        Measurements of the two ensembles from describe_ensemble().
    """
    bin_edges_A = np.linspace(3.0, 4.8, 61).tolist()
    for data, colour, label in ((unconstrained, RED, "unconstrained"), (constrained, BLACK, "with structure")):
        axis.hist(data["bonds"].ravel(), bins=bin_edges_A, density=True, histtype="step", color=colour, label=label)
    axis.set_xlabel("Cα–Cα bond length (Å)")
    axis.set_ylabel("Probability density (Å$^{-1}$)")
    # leave room above the histograms for the legend
    axis.set_ylim(top=1.3 * axis.get_ylim()[1])
    axis.legend(frameon=False, loc="upper left", fontsize=8)


def main() -> None:
    """Generate the two ensembles, print and save the comparison, and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdb", type=Path, default=DEFAULT_PDB, help="PDB file holding the folded domain")
    parser.add_argument(
        "--n-terminal",
        default=DEFAULT_N_TERMINAL_TAIL,
        help='sequence of the disordered tail before the domain ("" for none)',
    )
    parser.add_argument(
        "--c-terminal",
        default=DEFAULT_C_TERMINAL_TAIL,
        help='sequence of the disordered tail after the domain ("" for none)',
    )
    parser.add_argument(
        "--domain-residue",
        default=None,
        help="recode every residue of the folded domain as this amino acid (one letter, e.g. Y or K); "
        "by default the domain keeps its own sequence",
    )
    parser.add_argument("--conformations", type=int, default=DEFAULT_CONFORMATIONS, help="conformations per ensemble")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for both ensembles")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIRECTORY, help="directory to write into")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    # the constraint works out the full sequence: tail + domain + tail
    constraint = build_constraint(
        arguments.pdb, arguments.n_terminal, arguments.c_terminal, domain_residue=arguments.domain_residue
    )
    (group,) = constraint.rigid_groups()
    sequence = constraint.sequence
    summary = [
        f"sequence: {len(sequence)} residues; folded domain at residues {int(group.indices[0])}-"
        f"{int(group.indices[-1])} (0-based)",
        f"  {sequence}",
    ]
    if arguments.domain_residue is not None:
        summary.append(f"  every residue of the folded domain is recoded as {arguments.domain_residue}")

    settings = dict(
        conformations=arguments.conformations,
        seed=arguments.seed,
        return_structures=True,
        return_single_ensemble=True,
        # STARLING's own bars: denoising steps for each batch, then building and
        # relaxing the 3D structures
        show_progress_bar=True,
        show_per_step_progress_bar=True,
    )
    print(f"\n[1 of 2] generating {arguments.conformations} unconstrained conformations", flush=True)
    start = time.time()
    unconstrained_ensemble = generate(sequence, **settings)
    unconstrained_seconds = time.time() - start

    # remove_errors replaces the occasional conformation in which a tail is
    # caught against the domain and relaxation leaves a bond stretched
    print(
        f"\n[2 of 2] generating {arguments.conformations} conformations with the structure held "
        "(guidance makes this the slow one)",
        flush=True,
    )
    start = time.time()
    constrained_ensemble = generate(sequence, constraint=constraint, remove_errors=True, **settings)
    constrained_seconds = time.time() - start

    lines, unconstrained = describe_ensemble("Unconstrained", unconstrained_ensemble, group, unconstrained_seconds)
    summary += lines
    lines, constrained = describe_ensemble(
        "With StructureConstraint (remove_errors=True)", constrained_ensemble, group, constrained_seconds
    )
    summary += lines
    print("\n" + "\n".join(summary))
    (arguments.output / "summary.txt").write_text("\n".join(summary) + "\n")
    constrained_ensemble.save_trajectory(str(arguments.output / "ubiquitin_tails"))

    figure, axes = plt.subplots(2, 2, figsize=(7.5, 6.8))
    plot_mean_maps(axes[0, 0], unconstrained, constrained, group)
    plot_domain_distances(axes[0, 1], unconstrained, constrained, group)
    plot_superimposed_conformations(axes[1, 0], constrained, group)
    plot_bond_lengths(axes[1, 1], unconstrained, constrained)
    for axis in axes.ravel():
        axis.grid(False)
    figure.tight_layout()
    figure.savefig(arguments.output / "structure_demo.pdf", dpi=300)
    figure.savefig(arguments.output / "structure_demo.png", dpi=200)
    print(f"\nwrote the figure, summary and trajectory to {arguments.output}")


if __name__ == "__main__":
    main()
