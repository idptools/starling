"""
Demo: ensembles of the TDP-43 low-complexity domain with a helix at a chosen population.

The C-terminal low-complexity domain of human TDP-43 (residues 267-414) is
disordered apart from its conserved region, roughly residues 320-340, which
is partly alpha-helical in the monomer (Conicella, A.E., Zerze, G.H.,
Mittal, J. & Fawzi, N.L. (2016) Structure 24, 1537-1549). Here residues
321-340 are made helical with a HelicityConstraint.

A HelicityConstraint makes the region a helix in every conformation it is
given. An ensemble in which the helix is populated 20% of the time is
therefore made in two parts, 20% of its conformations generated with the
constraint and 80% without, which are then joined into one ensemble (helical
conformations first). The demo makes ensembles with the helix at 20%, 50%
and 100%, plus an unconstrained one for comparison, and reports

* how often each residue is helical in the 3D structures,
* how close the helix is to an ideal one, and its handedness,
* whether the chain is intact (bond lengths) and how its size changes.

Run it from anywhere:

    python helix_demo.py                            # 100 conformations per ensemble
    python helix_demo.py --conformations 20         # a quick look
    python helix_demo.py --populations 0.1 0.9      # other helix populations

Everything it writes goes into output/ next to this script (which git
ignores): helix_demo.pdf and .png, the summary printed to the screen as
summary.txt, and every ensemble as a .starling file plus a .pdb and .xtc
trajectory (tdp43_lcd_helix_020.starling and so on, named by the helix
population in percent). With the default 100 conformations per ensemble it
takes about seven minutes on an M-series Mac, most of it guidance for the
helical conformations.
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
from soursop.sstrajectory import SSTrajectory

from starling import generate
from starling.inference.constraints import HelicityConstraint
from starling.structure.coordinates import create_ca_topology_from_coords
from starling.structure.ensemble import Ensemble
from starling.utilities import helix_coordinates

# text stays editable in Illustrator
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Arial"

DEMO_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIRECTORY = DEMO_DIRECTORY / "output"

# residues 267-414 of human TDP-43 (UniProt Q13148)
TDP43_LCD = (
    "NRQLERSGRFGGNPGGFGNQGGFGNSRGGGAGLGNNQGSNMGGGMNFGAFSINPAMMAAAQAALQSSWGMMGMLASQQNQSGPSGNNQNQGNMQ"
    "REPNQAFGSGNNSYSGSNSGAAIGWGSASNAGSGSGFNGGFGSSMDSKSSGWGM"
)
LCD_FIRST_RESIDUE = 267

# the helical region in TDP-43 numbering, both ends included (AMMAAAQAALQSSWGMMGML)
DEFAULT_HELIX_FIRST_RESIDUE = 321
DEFAULT_HELIX_LAST_RESIDUE = 340

DEFAULT_POPULATIONS = (0.2, 0.5, 1.0)
DEFAULT_CONFORMATIONS = 100
DEFAULT_SEED = 2026

# A residue counts as helical if it lies in a run of this many residues that
# fits an ideal right-handed alpha-helix to within HELICAL_WINDOW_RMSD_A
# (C-alpha RMSD after superposition). Seven residues are about two turns
# (3.6 residues per turn), and tell helix from chain well: in the four
# ensembles this demo makes by default, 99% of the 2,380 runs inside a built
# helix are within 0.8 A of ideal after relaxation (the 5 runs over 1 A are
# frayed first or last turns), while only 2 of the 52,380 other runs are
# under 1 A. Runs of five residues do worse: 317 of the other runs are under
# 1 A.
HELICAL_WINDOW_RESIDUES = 7
HELICAL_WINDOW_RMSD_A = 1.0

# Mpipi-GG bond length, and how far from it a bond has to be to count as broken
BOND_LENGTH_A = 3.81
BROKEN_BOND_DEVIATION_A = 1.0

# residues shown either side of the helix in the distance map panel
MAP_FLANK_RESIDUES = 20

RG_HISTOGRAM_BINS = 20

NM_TO_ANGSTROM = 10.0

# xmgrace colour order
COLOURS = ("black", "red", "blue", "green", "purple")
BLACK, RED, BLUE = COLOURS[0], COLOURS[1], COLOURS[2]


def join_ensembles(parts: list[Ensemble]) -> Ensemble:
    """
    Join ensembles of the same sequence into one, keeping their 3D structures.

    Parameters
    ----------
    parts : list of Ensemble
        Ensembles of the same sequence, each with 3D structures. At least one.

    Returns
    -------
    Ensemble
        One ensemble holding the conformations of every part, in the order
        given, with the distance maps and structures of each.
    """
    sequence = parts[0].sequence
    for part in parts:
        if part.sequence != sequence:
            raise ValueError("only ensembles of the same sequence can be joined")
    if len(parts) == 1:
        return parts[0]

    distance_maps = np.concatenate([part.distance_maps() for part in parts], axis=0)
    # mdtraj coordinates, so nanometers
    coordinates_nm = np.concatenate([part.trajectory.traj.xyz for part in parts], axis=0)
    trajectory = SSTrajectory(TRJ=create_ca_topology_from_coords(sequence, coordinates_nm)).proteinTrajectoryList[0]
    joined = Ensemble(distance_maps, sequence, ssprot_ensemble=trajectory, ionic_strength=parts[0].ionic_strength)

    # a hand-made Ensemble does not know which network weights made it
    for key in ("DEFAULT_ENCODER_WEIGHTS_PATH", "DEFAULT_DDPM_WEIGHTS_PATH"):
        joined.metadata[key] = parts[0].metadata[key]
    return joined


def generate_with_helix_population(
    sequence: str,
    helix_start: int,
    helix_end: int,
    population: float,
    n_conformations: int,
    seed: int,
) -> tuple[Ensemble, int]:
    """
    Generate an ensemble in which a region is helical in a fraction of the conformations.

    Parameters
    ----------
    sequence : str
        Amino acid sequence.
    helix_start : int
        Index of the first helical residue (0-based).
    helix_end : int
        Index one past the last helical residue.
    population : float
        Fraction of the conformations in which the region is a helix, 0 to 1.
        Rounded to a whole number of conformations.
    n_conformations : int
        Number of conformations in the ensemble.
    seed : int
        Random seed. The helical conformations use seed and the others
        seed + 1, so that they are not the same noise denoised twice.

    Returns
    -------
    tuple
        [0] Ensemble: the ensemble with 3D structures, helical conformations first.
        [1] int: how many of its conformations are helical.
    """
    if not 0.0 <= population <= 1.0:
        raise ValueError(f"the helix population must be between 0 and 1, got {population}")
    n_helical = int(round(population * n_conformations))
    # remove_errors replaces the occasional conformation (about 1 in 100, with
    # or without the constraint) that relaxation leaves with a stretched bond
    settings = dict(
        return_structures=True,
        return_single_ensemble=True,
        remove_errors=True,
        show_progress_bar=False,
        show_per_step_progress_bar=False,
        verbose=False,
    )

    parts: list[Ensemble] = []
    if n_helical > 0:
        constraint = HelicityConstraint(resid_start=helix_start, resid_end=helix_end, verbose=False)
        parts.append(generate(sequence, conformations=n_helical, seed=seed, constraint=constraint, **settings))
    if n_helical < n_conformations:
        parts.append(generate(sequence, conformations=n_conformations - n_helical, seed=seed + 1, **settings))
    return join_ensembles(parts), n_helical


def window_rmsd_to_ideal_helix(coordinates: np.ndarray, window: int = HELICAL_WINDOW_RESIDUES) -> np.ndarray:
    """
    C-alpha RMSD of every run of residues to an ideal right-handed alpha-helix.

    Each run of window consecutive residues is superimposed on an ideal
    helix of the same length by a rotation and translation, never a
    reflection, so a left-handed helix does not fit. The RMSD after the best
    rotation follows from the singular values s1 >= s2 >= s3 of the
    covariance matrix H of the two centred sets of points (Kabsch, W. (1978)
    Acta Cryst. A34, 827-828):

        RMSD^2 = (|X|^2 + |Y|^2 - 2 (s1 + s2 + sign(det H) s3)) / window

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    window : int, optional
        Number of residues in a run. Default HELICAL_WINDOW_RESIDUES.

    Returns
    -------
    np.ndarray
        RMSD in Angstroms, shape (n_frames, n_residues - window + 1); entry
        [f, i] is for residues i to i + window - 1 of conformation f.
    """
    n_windows = coordinates.shape[1] - window + 1
    ideal = helix_coordinates(window)
    ideal = ideal - ideal.mean(axis=0)

    # (n_frames, n_windows, window, 3)
    starts = np.arange(n_windows)[:, None] + np.arange(window)[None, :]
    runs = coordinates[:, starts]
    runs = runs - runs.mean(axis=2, keepdims=True)

    covariance = np.einsum("fwri,rj->fwij", runs, ideal)
    singular_values = np.linalg.svd(covariance, compute_uv=False)
    handedness = np.sign(np.linalg.det(covariance))
    overlap = singular_values[..., 0] + singular_values[..., 1] + handedness * singular_values[..., 2]
    squared = ((runs**2).sum(axis=(2, 3)) + (ideal**2).sum() - 2.0 * overlap) / window
    # rounding can leave a perfect fit a hair below zero
    return np.asarray(np.sqrt(np.clip(squared, 0.0, None)))


def helical_residues(coordinates: np.ndarray) -> np.ndarray:
    """
    Which residues of which conformations are helical.

    A residue is helical if it is in at least one run of
    HELICAL_WINDOW_RESIDUES residues within HELICAL_WINDOW_RMSD_A of an ideal
    right-handed alpha-helix (see window_rmsd_to_ideal_helix).

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).

    Returns
    -------
    np.ndarray
        Boolean array of shape (n_frames, n_residues).
    """
    helical_windows = window_rmsd_to_ideal_helix(coordinates) < HELICAL_WINDOW_RMSD_A
    helical = np.zeros(coordinates.shape[:2], dtype=bool)
    for offset in range(HELICAL_WINDOW_RESIDUES):
        helical[:, offset : offset + helical_windows.shape[1]] |= helical_windows
    return helical


def superimpose_on_helix(coordinates: np.ndarray, helix_start: int, helix_end: int) -> np.ndarray:
    """
    Move every conformation so that its helical region lies on an ideal helix.

    Each conformation is rotated and translated as a whole by the best fit
    (Kabsch, W. (1976) Acta Cryst. A32, 922-923) of its helical region to an
    ideal right-handed alpha-helix whose axis is the z axis.

    Parameters
    ----------
    coordinates : np.ndarray
        Conformations in Angstroms, shape (n_frames, n_residues, 3).
    helix_start, helix_end : int
        The helical region, 0-based with the end exclusive.

    Returns
    -------
    np.ndarray
        The superimposed conformations, with the centre of the helix at the
        origin and its axis along z, same shape as coordinates.
    """
    reference = helix_coordinates(helix_end - helix_start)
    reference = reference - reference.mean(axis=0)
    superimposed = np.empty_like(coordinates)
    for frame, xyz in enumerate(coordinates):
        centred = xyz - xyz[helix_start:helix_end].mean(axis=0)
        covariance = centred[helix_start:helix_end].T @ reference
        left, _, right_transposed = np.linalg.svd(covariance)
        # flip the last axis if needed, so the fit is a rotation and not a reflection
        left[:, -1] *= np.sign(np.linalg.det(left @ right_transposed))
        superimposed[frame] = centred @ (left @ right_transposed)
    return superimposed


def describe_ensemble(
    label: str, ensemble: Ensemble, n_helical: int, helix_start: int, helix_end: int, seconds: float
) -> tuple[list[str], dict]:
    """
    Measure the helix in an ensemble's structures and how intact its chains are.

    Parameters
    ----------
    label : str
        Name of the ensemble, for the summary.
    ensemble : Ensemble
        The ensemble, with 3D structures, helical conformations first.
    n_helical : int
        How many conformations were generated with the HelicityConstraint.
    helix_start, helix_end : int
        The helical region, 0-based with the end exclusive.
    seconds : float
        How long the ensemble took to generate, in seconds.

    Returns
    -------
    tuple
        [0] list of str: the lines of a readable summary.
        [1] dict: 'coordinates' (Angstroms), 'helical' (boolean, shape
            (n_frames, n_residues)), 'structure_maps' (distance maps of the
            3D structures in Angstroms), 'radius_of_gyration' (Angstroms)
            and 'n_helical'.
    """
    coordinates = ensemble.trajectory.traj.xyz.astype(np.float64) * NM_TO_ANGSTROM
    n_frames = len(coordinates)
    structure_maps = np.linalg.norm(coordinates[:, :, None] - coordinates[:, None], axis=-1)
    helical = helical_residues(coordinates)
    in_region = helical[:, helix_start:helix_end]

    # the whole region against an ideal helix, and against its mirror image
    region_length = helix_end - helix_start
    region = coordinates[:, helix_start:helix_end]
    region_rmsd = window_rmsd_to_ideal_helix(region, window=region_length)[:, 0]
    mirrored_region = region * np.array([-1.0, 1.0, 1.0])
    mirror_rmsd = window_rmsd_to_ideal_helix(mirrored_region, window=region_length)[:, 0]

    # i to i+3 is 5.05 A in an ideal alpha-helix
    i_to_i3 = np.stack([structure_maps[:, i, i + 3] for i in range(helix_start, helix_end - 3)], axis=1)

    bonds = np.linalg.norm(np.diff(coordinates, axis=1), axis=-1)
    broken = np.abs(bonds - BOND_LENGTH_A) > BROKEN_BOND_DEVIATION_A
    radius_of_gyration = np.asarray(ensemble.radius_of_gyration())
    end_to_end = np.asarray(ensemble.end_to_end_distance())

    lines = [
        f"{label} ({n_frames} conformations, {n_helical} generated with the helix, {seconds:.0f} s)",
        f"  helical fraction of the region, structures  : {in_region.mean():6.3f}",
        f"  conformations with the whole region helical : {int(in_region.all(axis=1).sum())} of {n_frames}",
        f"  helical fraction outside the region         : "
        f"{np.delete(helical, np.arange(helix_start, helix_end), axis=1).mean():6.3f}",
    ]
    for name, frames in (("with helix", slice(0, n_helical)), ("without", slice(n_helical, n_frames))):
        if region_rmsd[frames].size == 0:
            continue
        lines += [
            f"  region C-alpha RMSD to an ideal helix, {name:<10}: {region_rmsd[frames].mean():6.2f} +/- "
            f"{region_rmsd[frames].std():.2f} A (max {region_rmsd[frames].max():.2f})",
            f"  i to i+3 distance in the region, {name:<10}     : {i_to_i3[frames].mean():6.2f} +/- "
            f"{i_to_i3[frames].std():.2f} A",
        ]
    lines += [
        f"  generated with the helix but left-handed    : {int((mirror_rmsd < region_rmsd)[:n_helical].sum())}",
        f"  bond lengths                                : {bonds.mean():6.2f} +/- {bonds.std():.2f} A "
        f"(range {bonds.min():.2f}-{bonds.max():.2f})",
        f"  bonds over {BROKEN_BOND_DEVIATION_A:.0f} A from {BOND_LENGTH_A} A                 : {int(broken.sum())} of "
        f"{bonds.size}",
        f"  radius of gyration                          : {radius_of_gyration.mean():6.1f} +/- "
        f"{radius_of_gyration.std():.1f} A",
        f"  end-to-end distance                         : {end_to_end.mean():6.1f} +/- {end_to_end.std():.1f} A",
    ]
    measurements = {
        "coordinates": coordinates,
        "helical": helical,
        "structure_maps": structure_maps,
        "radius_of_gyration": radius_of_gyration,
        "n_helical": n_helical,
    }
    return lines, measurements


def plot_helical_fraction(axis: Axes, measurements: dict[float, dict]) -> None:
    """
    How often each residue is helical in each ensemble.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    measurements : dict
        Measurements from describe_ensemble() for each helix population.
    """
    for colour, (population, data) in zip(COLOURS, measurements.items()):
        residues = LCD_FIRST_RESIDUE + np.arange(data["helical"].shape[1])
        axis.plot(
            residues, data["helical"].mean(axis=0), color=colour, linewidth=1.0, label=f"{100 * population:.0f}%"
        )
    axis.set_xlim(residues[0], residues[-1])
    axis.set_ylim(-0.02, 1.05)
    axis.set_xlabel("Residue (TDP-43 numbering)")
    axis.set_ylabel("Fraction of conformations helical")
    axis.legend(frameon=False, fontsize=8, loc="upper right", title="Helix population", title_fontsize=8)


def plot_mean_maps(axis: Axes, without_helix: dict, with_helix: dict, helix_start: int, helix_end: int) -> None:
    """
    Mean distance maps around the helix for two ensembles, one in each triangle.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    without_helix, with_helix : dict
        Measurements of the two ensembles from describe_ensemble(); the
        first is drawn above the diagonal and the second below it.
    helix_start, helix_end : int
        The helical region, 0-based with the end exclusive.
    """
    n_residues = without_helix["structure_maps"].shape[1]
    first = max(0, helix_start - MAP_FLANK_RESIDUES)
    last = min(n_residues, helix_end + MAP_FLANK_RESIDUES)
    above_diagonal = np.triu(np.ones((n_residues, n_residues), dtype=bool), k=1)
    combined = np.where(
        above_diagonal, without_helix["structure_maps"].mean(axis=0), with_helix["structure_maps"].mean(axis=0)
    )[first:last, first:last]

    # pixel centres sit on residue numbers
    extent = (
        LCD_FIRST_RESIDUE + first - 0.5,
        LCD_FIRST_RESIDUE + last - 0.5,
        LCD_FIRST_RESIDUE + last - 0.5,
        LCD_FIRST_RESIDUE + first - 0.5,
    )
    image = axis.imshow(combined, cmap="viridis", origin="upper", extent=extent)
    for edge in (LCD_FIRST_RESIDUE + helix_start - 0.5, LCD_FIRST_RESIDUE + helix_end - 0.5):
        axis.axhline(edge, color=BLACK, linewidth=0.8)
        axis.axvline(edge, color=BLACK, linewidth=0.8)
    axis.set_xlabel("Residue (TDP-43 numbering)")
    axis.set_ylabel("Residue (TDP-43 numbering)")
    axis.text(0.97, 0.97, "unconstrained", transform=axis.transAxes, ha="right", va="top", color="white", fontsize=8)
    axis.text(0.03, 0.03, "with helix", transform=axis.transAxes, ha="left", va="bottom", color="white", fontsize=8)
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Mean distance in structures (Å)")


def plot_superimposed_conformations(axis: Axes, with_helix: dict, helix_start: int, helix_end: int) -> None:
    """
    Helical conformations superimposed on the helix, seen from its side.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    with_helix : dict
        Measurements from describe_ensemble() of an ensemble; only the
        conformations generated with the helix are drawn.
    helix_start, helix_end : int
        The helical region, 0-based with the end exclusive.
    """
    coordinates = with_helix["coordinates"][: with_helix["n_helical"]]
    superimposed = superimpose_on_helix(coordinates, helix_start, helix_end)
    # the helix axis is z, drawn left to right
    for xyz in superimposed:
        axis.plot(xyz[: helix_start + 1, 2], xyz[: helix_start + 1, 0], color=RED, linewidth=0.4, alpha=0.5)
        axis.plot(xyz[helix_end - 1 :, 2], xyz[helix_end - 1 :, 0], color=BLUE, linewidth=0.4, alpha=0.5)
    axis.plot(superimposed[0, helix_start:helix_end, 2], superimposed[0, helix_start:helix_end, 0], color=BLACK)
    first_residue = LCD_FIRST_RESIDUE
    last_residue = LCD_FIRST_RESIDUE + coordinates.shape[1] - 1
    helix_first, helix_last = LCD_FIRST_RESIDUE + helix_start, LCD_FIRST_RESIDUE + helix_end - 1
    for colour, label in (
        (RED, f"{first_residue}–{helix_first}"),
        (BLACK, f"helix, {helix_first}–{helix_last}"),
        (BLUE, f"{helix_last}–{last_residue}"),
    ):
        axis.plot([], [], color=colour, label=label)
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Position along the helix axis (Å)")
    axis.set_ylabel("Position across the helix axis (Å)")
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


def plot_radius_of_gyration(axis: Axes, measurements: dict[float, dict]) -> None:
    """
    Distributions of the radius of gyration in each ensemble.

    Parameters
    ----------
    axis : Axes
        Axes to draw on.
    measurements : dict
        Measurements from describe_ensemble() for each helix population.
    """
    every_value = np.concatenate([data["radius_of_gyration"] for data in measurements.values()])
    bin_edges_A = np.linspace(every_value.min(), every_value.max(), RG_HISTOGRAM_BINS + 1).tolist()
    for colour, (population, data) in zip(COLOURS, measurements.items()):
        axis.hist(
            data["radius_of_gyration"],
            bins=bin_edges_A,
            density=True,
            histtype="step",
            color=colour,
            label=f"{100 * population:.0f}%",
        )
    axis.set_xlabel("Radius of gyration (Å)")
    axis.set_ylabel("Probability density (Å$^{-1}$)")
    # leave room above the histograms for the legend
    axis.set_ylim(top=1.35 * axis.get_ylim()[1])
    axis.legend(frameon=False, fontsize=8, loc="upper left", ncol=2, title="Helix population", title_fontsize=8)


def main() -> None:
    """Generate the ensembles, print and save the comparison, and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--populations",
        type=float,
        nargs="+",
        default=list(DEFAULT_POPULATIONS),
        help="helix populations to generate, each between 0 and 1 (an unconstrained ensemble is always made too)",
    )
    parser.add_argument("--helix-first", type=int, default=DEFAULT_HELIX_FIRST_RESIDUE, help="first helical residue")
    parser.add_argument("--helix-last", type=int, default=DEFAULT_HELIX_LAST_RESIDUE, help="last helical residue")
    parser.add_argument("--conformations", type=int, default=DEFAULT_CONFORMATIONS, help="conformations per ensemble")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIRECTORY, help="directory to write into")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    # TDP-43 numbering, both ends included -> 0-based with the end exclusive
    helix_start = arguments.helix_first - LCD_FIRST_RESIDUE
    helix_end = arguments.helix_last - LCD_FIRST_RESIDUE + 1
    populations = sorted({0.0, *arguments.populations})
    if len(populations) > len(COLOURS):
        raise ValueError(f"at most {len(COLOURS) - 1} helix populations can be drawn, one colour each")

    summary = [
        f"TDP-43 low-complexity domain, residues {LCD_FIRST_RESIDUE}-{LCD_FIRST_RESIDUE + len(TDP43_LCD) - 1} "
        f"({len(TDP43_LCD)} residues)",
        f"helix at residues {arguments.helix_first}-{arguments.helix_last} "
        f"({TDP43_LCD[helix_start:helix_end]}; 0-based indices {helix_start}-{helix_end - 1})",
        f"a residue is helical if it is in a run of {HELICAL_WINDOW_RESIDUES} residues within "
        f"{HELICAL_WINDOW_RMSD_A} A (C-alpha RMSD) of an ideal right-handed alpha-helix",
        "in every ensemble the conformations generated with the helix come first",
    ]

    measurements: dict[float, dict] = {}
    for index, population in enumerate(populations):
        start = time.time()
        # two seeds per ensemble: one for its helical conformations, one for the rest
        ensemble, n_helical = generate_with_helix_population(
            TDP43_LCD, helix_start, helix_end, population, arguments.conformations, arguments.seed + 2 * index
        )
        seconds = time.time() - start

        label = f"Helix population {100 * population:.0f}%"
        lines, measurements[population] = describe_ensemble(
            label, ensemble, n_helical, helix_start, helix_end, seconds
        )
        summary += [""] + lines
        print("\n".join(lines) + "\n", flush=True)

        prefix = str(arguments.output / f"tdp43_lcd_helix_{round(100 * population):03d}")
        ensemble.save(prefix, verbose=False)
        ensemble.save_trajectory(prefix)

    (arguments.output / "summary.txt").write_text("\n".join(summary) + "\n")

    most_helical = measurements[populations[-1]]
    figure, axes = plt.subplots(2, 2, figsize=(7.5, 6.8))
    plot_helical_fraction(axes[0, 0], measurements)
    plot_mean_maps(axes[0, 1], measurements[0.0], most_helical, helix_start, helix_end)
    plot_superimposed_conformations(axes[1, 0], most_helical, helix_start, helix_end)
    plot_radius_of_gyration(axes[1, 1], measurements)
    for axis in axes.ravel():
        axis.grid(False)
    figure.tight_layout()
    figure.savefig(arguments.output / "helix_demo.pdf", dpi=300)
    figure.savefig(arguments.output / "helix_demo.png", dpi=200)
    print(f"wrote the figure, summary, ensembles and trajectories to {arguments.output}")


if __name__ == "__main__":
    main()
