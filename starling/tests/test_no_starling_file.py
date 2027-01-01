"""
Tests for saving the structure files without the .starling file.

generate(write_starling_file=False), or --no-starling on the command line,
writes only the .pdb/.xtc files and puts what the .starling file records
besides the distance maps and structures into starling_info.txt.

The first tests need no model weights: they stub generate() or build a small
ensemble by hand. The last ones run the real models (marked slow /
requires_weights).
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from starling import generate
from starling.scripts import starling_main_cli as cli
from starling.structure.ensemble import Ensemble, load_ensemble
from starling.utilities import STARLING_INFO_FILENAME, append_starling_info

SEQUENCE = "MKVLDEGSSPQRA"

# argparse's parser.error() exits with 2
ARGPARSE_ERROR_EXIT_CODE = 2

IONIC_STRENGTH_MM = 150.0
N_CONFORMATIONS = 4


def read_info_blocks(info_path: Path) -> list[dict[str, str]]:
    """
    Parse a starling_info.txt file.

    Parameters
    ----------
    info_path : pathlib.Path
        The starling_info.txt file.

    Returns
    -------
    list of dict
        One ``{KEY: value}`` dictionary per ensemble, in file order.
    """
    blocks = []
    for block_text in info_path.read_text().strip().split("\n\n"):
        block = {}
        for line in block_text.splitlines():
            key, value = line.split(" : ", maxsplit=1)
            block[key.strip()] = value
        blocks.append(block)
    return blocks


def small_ensemble() -> Ensemble:
    """
    Build an ensemble of straight chains by hand (no models needed).

    Returns
    -------
    starling.structure.ensemble.Ensemble
        ``N_CONFORMATIONS`` identical conformations of ``SEQUENCE`` with
        3.8 A between neighbouring residues.
    """
    positions = 3.8 * np.arange(len(SEQUENCE))
    distance_map = np.abs(positions[:, None] - positions[None, :])
    distance_maps = np.repeat(distance_map[None, :, :], N_CONFORMATIONS, axis=0)
    return Ensemble(distance_maps, SEQUENCE, ionic_strength=IONIC_STRENGTH_MM)


def run_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *arguments: str) -> dict[str, Any]:
    """
    Run the starling command line with generate() stubbed out.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace generate() and sys.argv for this test only.
    tmp_path : pathlib.Path
        Existing directory passed as the output directory.
    *arguments : str
        Extra command-line arguments, after the sequence and -o.

    Returns
    -------
    dict
        The keyword arguments the command line passed to generate().
    """
    seen: dict[str, Any] = {}
    monkeypatch.setattr(cli, "generate", lambda **kwargs: seen.update(kwargs))
    monkeypatch.setattr(sys, "argv", ["starling", SEQUENCE, "-o", str(tmp_path), *arguments])
    cli.main()
    return seen


def test_generate_writes_the_starling_file_by_default() -> None:
    assert inspect.signature(generate).parameters["write_starling_file"].default is True


@pytest.mark.parametrize("arguments,expected", [([], True), (["--no-starling"], False)])
def test_cli_passes_no_starling_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str], expected: bool
) -> None:
    seen = run_cli(monkeypatch, tmp_path, *arguments)
    assert seen["write_starling_file"] is expected
    assert seen["return_structures"] is True


def test_cli_refuses_no_starling_with_no_structures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch, tmp_path, "--no-starling", "--no-structures")
    assert error.value.code == ARGPARSE_ERROR_EXIT_CODE


def test_generate_refuses_saving_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="would save nothing"):
        generate(SEQUENCE, output_directory=str(tmp_path), return_structures=False, write_starling_file=False)


def test_generate_refuses_a_non_boolean(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="write_starling_file must be True or False"):
        generate(SEQUENCE, output_directory=str(tmp_path), write_starling_file="no")


def test_info_file_holds_the_starling_metadata(tmp_path: Path) -> None:
    ensemble = small_ensemble()
    structure_filenames = ["chain_STARLING.pdb", "chain_STARLING.xtc"]

    info_path = Path(append_starling_info(ensemble, "chain", tmp_path, structure_filenames))

    assert info_path == tmp_path / STARLING_INFO_FILENAME
    (block,) = read_info_blocks(info_path)
    assert block == {
        "NAME": "chain",
        "SEQUENCE": SEQUENCE,
        "NUMBER_OF_RESIDUES": str(len(SEQUENCE)),
        "NUMBER_OF_CONFORMATIONS": str(N_CONFORMATIONS),
        "IONIC_STRENGTH_MM": str(IONIC_STRENGTH_MM),
        "VERSION": ensemble.metadata["VERSION"],
        "DATE": ensemble.metadata["DATE"],
        "DEFAULT_ENCODER_WEIGHTS_PATH": ensemble.metadata["DEFAULT_ENCODER_WEIGHTS_PATH"],
        "DEFAULT_DDPM_WEIGHTS_PATH": ensemble.metadata["DEFAULT_DDPM_WEIGHTS_PATH"],
        "STRUCTURE_FILES": "chain_STARLING.pdb, chain_STARLING.xtc",
    }


def test_info_file_matches_what_a_starling_file_records(tmp_path: Path) -> None:
    ensemble = small_ensemble()
    ensemble.save(str(tmp_path / "chain.starling"), verbose=False)
    reloaded = load_ensemble(str(tmp_path / "chain.starling"))

    (block,) = read_info_blocks(Path(append_starling_info(ensemble, "chain", tmp_path, ["chain_STARLING.pdb"])))

    assert block["SEQUENCE"] == reloaded.sequence
    assert int(block["NUMBER_OF_CONFORMATIONS"]) == len(reloaded)
    assert float(block["IONIC_STRENGTH_MM"]) == reloaded.ionic_strength
    for key in ("VERSION", "DATE", "DEFAULT_ENCODER_WEIGHTS_PATH", "DEFAULT_DDPM_WEIGHTS_PATH"):
        assert block[key] == reloaded.metadata[key]


def test_info_file_is_appended_to(tmp_path: Path) -> None:
    ensemble = small_ensemble()
    append_starling_info(ensemble, "first", tmp_path, ["first_STARLING.pdb"])
    append_starling_info(ensemble, "second", tmp_path, ["second_STARLING.pdb"])

    blocks = read_info_blocks(tmp_path / STARLING_INFO_FILENAME)

    assert [block["NAME"] for block in blocks] == ["first", "second"]
    assert [block["STRUCTURE_FILES"] for block in blocks] == ["first_STARLING.pdb", "second_STARLING.pdb"]


def test_info_file_needs_structure_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No structure files were written"):
        append_starling_info(small_ensemble(), "chain", tmp_path, [])
    assert not (tmp_path / STARLING_INFO_FILENAME).exists()


@pytest.mark.slow
@pytest.mark.requires_weights
def test_no_starling_run_writes_structures_and_info_only(tmp_path: Path) -> None:
    with_file = tmp_path / "with_file"
    without_file = tmp_path / "without_file"
    with_file.mkdir()
    without_file.mkdir()
    settings = {"conformations": N_CONFORMATIONS, "seed": 1, "show_progress_bar": False}

    generate(SEQUENCE, output_directory=str(with_file), output_name="chain", **settings)
    ensembles = generate(
        SEQUENCE, output_directory=str(without_file), output_name="chain", write_starling_file=False, **settings
    )

    assert sorted(path.name for path in with_file.iterdir()) == [
        "chain.starling",
        "chain_STARLING.pdb",
        "chain_STARLING.xtc",
    ]
    assert sorted(path.name for path in without_file.iterdir()) == [
        "chain_STARLING.pdb",
        "chain_STARLING.xtc",
        STARLING_INFO_FILENAME,
    ]

    # the structure files are the same ones a normal run writes
    assert (without_file / "chain_STARLING.xtc").read_bytes() == (with_file / "chain_STARLING.xtc").read_bytes()
    assert (without_file / "chain_STARLING.pdb").read_bytes() == (with_file / "chain_STARLING.pdb").read_bytes()

    # and the info file says what the .starling file would have, apart from
    # the time the two runs were made
    reloaded = load_ensemble(str(with_file / "chain.starling"))
    (block,) = read_info_blocks(without_file / STARLING_INFO_FILENAME)
    assert block["NAME"] == "chain"
    assert block["SEQUENCE"] == reloaded.sequence == SEQUENCE
    assert int(block["NUMBER_OF_CONFORMATIONS"]) == len(reloaded) == N_CONFORMATIONS
    assert float(block["IONIC_STRENGTH_MM"]) == reloaded.ionic_strength
    for key in ("VERSION", "DEFAULT_ENCODER_WEIGHTS_PATH", "DEFAULT_DDPM_WEIGHTS_PATH"):
        assert block[key] == reloaded.metadata[key]
    assert block["STRUCTURE_FILES"] == "chain_STARLING.pdb, chain_STARLING.xtc"

    # the ensemble handed back still has its distance maps and structures
    assert ensembles["chain"].has_structures
    assert len(ensembles["chain"]) == N_CONFORMATIONS


@pytest.mark.slow
@pytest.mark.requires_weights
def test_no_starling_run_with_a_pdb_trajectory(tmp_path: Path) -> None:
    generate(
        SEQUENCE,
        conformations=N_CONFORMATIONS,
        output_directory=str(tmp_path),
        output_name="chain",
        pdb_trajectory=True,
        write_starling_file=False,
        show_progress_bar=False,
    )

    assert sorted(path.name for path in tmp_path.iterdir()) == ["chain_STARLING.pdb", STARLING_INFO_FILENAME]
    (block,) = read_info_blocks(tmp_path / STARLING_INFO_FILENAME)
    assert block["STRUCTURE_FILES"] == "chain_STARLING.pdb"
