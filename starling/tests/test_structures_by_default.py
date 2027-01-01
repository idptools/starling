"""
Tests for 3D structures being made by default (from STARLING 3.0.0).

generate() defaults to return_structures=True, and the starling command
line builds structures unless --no-structures is given; -r is still
accepted and asks for what is now the default.

The command-line tests stub generate(), so they need no model weights. The
last test runs the real models (marked slow / requires_weights).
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

SEQUENCE = "MKVLDEGSSPQRA"

# exit codes: argparse's parser.error() exits with 2, and the CLI's own
# "--relax needs structures" check exits with 1
ARGPARSE_ERROR_EXIT_CODE = 2
RELAX_WITHOUT_STRUCTURES_EXIT_CODE = 1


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


def test_generate_returns_structures_by_default() -> None:
    assert inspect.signature(generate).parameters["return_structures"].default is True


@pytest.mark.parametrize(
    "arguments,expected_structures,expected_relax",
    [
        ([], True, "fast"),
        (["-r"], True, "fast"),
        (["--return_structures"], True, "fast"),
        (["--relax"], True, "fast"),
        (["--relax", "full"], True, "full"),
        (["--no-relax"], True, False),
        (["--no-structures"], False, False),
        (["--no-structures", "--no-relax"], False, False),
    ],
)
def test_cli_builds_structures_unless_told_not_to(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arguments: list[str],
    expected_structures: bool,
    expected_relax: str | bool,
) -> None:
    seen = run_cli(monkeypatch, tmp_path, *arguments)
    assert seen["return_structures"] is expected_structures
    assert type(seen["relax"]) is type(expected_relax)
    assert seen["relax"] == expected_relax


def test_cli_refuses_r_with_no_structures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch, tmp_path, "-r", "--no-structures")
    assert error.value.code == ARGPARSE_ERROR_EXIT_CODE


@pytest.mark.parametrize("arguments", [["--relax"], ["--relax", "fast"]])
def test_cli_refuses_relax_with_no_structures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch, tmp_path, "--no-structures", *arguments)
    assert error.value.code == RELAX_WITHOUT_STRUCTURES_EXIT_CODE


def test_cli_compile_forces_needs_no_r(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = run_cli(monkeypatch, tmp_path, "--compile-forces")
    assert seen["compile_forces"] is True
    assert seen["return_structures"] is True
    assert seen["relax"] == "fast"


@pytest.mark.parametrize("arguments", [["--no-structures"], ["--no-relax"]])
def test_cli_compile_forces_refuses_no_structures_and_no_relax(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch, tmp_path, "--compile-forces", *arguments)
    assert error.value.code == ARGPARSE_ERROR_EXIT_CODE


def test_cli_help_lists_no_structures(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["starling", "--help"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 0
    assert "--no-structures" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.requires_weights
def test_generate_makes_structures_unless_told_not_to() -> None:
    n_conformations = 4
    seed = 3

    by_default = generate(SEQUENCE, conformations=n_conformations, seed=seed, return_single_ensemble=True)
    without_structures = generate(
        SEQUENCE, conformations=n_conformations, seed=seed, return_structures=False, return_single_ensemble=True
    )

    assert by_default.has_structures
    assert by_default.trajectory.traj.xyz.shape == (n_conformations, len(SEQUENCE), 3)
    assert not without_structures.has_structures

    # building structures draws its own random numbers, so the distance maps are the same either way
    np.testing.assert_array_equal(by_default.distance_maps(), without_structures.distance_maps())
