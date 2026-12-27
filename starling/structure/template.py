"""
Templates for sequences that are part folded and part disordered (EXPERIMENTAL).

Generating disordered regions around folded domains is experimental: the
folded parts are held as they are in the known structure, but how the
disordered regions interact with them has not been validated. See the
warning on starling.inference.constraints.StructureConstraint. The
functions here may change.

A StructureTemplate pairs a full sequence with the rigid groups in it: the
residues whose C-alpha coordinates are known and held fixed relative to one
another (folded domains). Everything else in the sequence is disordered and
left for STARLING to generate.

structure_template_from_pdb() builds a template from one chain of a PDB
file, to which disordered tails and loops can be added::

    template = structure_template_from_pdb(
        "1ubq.pdb",
        n_terminal="MSDNGSEQKPSGRDEGSSPKTEESGSGNQAPS",
        c_terminal="GSPEKSSGDRTQEGSNKPAAPSGESGDKNQSGSEPRTSEG",
    )
    template.sequence        # tail + ubiquitin + tail
    template.rigid_groups    # one group: ubiquitin's 76 residues

Pass a template to starling.inference.constraints.StructureConstraint to
generate ensembles in which the folded parts are held as they are in the
PDB file.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from starling import configs
from starling.structure.rigid_groups import MIN_RIGID_GROUP_RESIDUES, RigidGroup, validate_rigid_groups

# Two consecutive residues of a chain count as bonded if their C-alpha atoms
# are no further apart than this (Angstroms). A trans peptide puts them 3.8 A
# apart and a cis peptide 2.9 A. The angle between consecutive C-alpha
# virtual bonds is not below about 80 degrees in proteins, so two residues
# with one missing between them are at least 2 * 3.8 * sin(40 deg) = 4.9 A
# apart; the limit sits between the two, with room for the bonds of poorly
# refined structures (lysozyme 1LYZ, from 1975, has one of 4.5 A).
MAX_BONDED_CA_DISTANCE: Final[float] = 4.6

# Marks, in StructureTemplate.residue_numbers, a residue that was added to
# the structure rather than read from it
ADDED_RESIDUE: Final[int] = -1

# PDB residue names of the amino acids STARLING knows, with their one-letter codes
THREE_TO_ONE: Final[dict[str, str]] = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


def _check_sequence(sequence: str, what: str) -> None:
    """
    Check that a sequence holds only the 20 canonical amino acids.

    Parameters
    ----------
    sequence : str
        The sequence, in upper-case one-letter codes. May be empty.
    what : str
        What the sequence is, for the error message.

    Raises
    ------
    ValueError
        If the sequence is not a string or holds anything but the 20
        canonical amino acids.
    """
    if not isinstance(sequence, str):
        raise ValueError(f"{what} must be a string of one-letter amino acid codes, got {type(sequence).__name__}")
    unknown = sorted(set(sequence) - set(configs.VALID_AA))
    if unknown:
        raise ValueError(
            f"{what} contains {unknown}; only the 20 canonical amino acids ({configs.VALID_AA}, upper case) can be used"
        )


@dataclass(frozen=True, eq=False)
class StructureTemplate:
    """
    A sequence and the folded parts of it whose coordinates are known (EXPERIMENTAL).

    Templates are for starling.inference.constraints.StructureConstraint,
    which is experimental; see the warning there.

    Attributes
    ----------
    sequence : str
        The full sequence, folded and disordered residues together.
    rigid_groups : tuple of RigidGroup
        The folded parts: each group's residues (as 0-based indices into
        sequence) and their C-alpha coordinates in Angstroms. Each group is
        held rigid; different groups can move relative to one another.
    residue_numbers : tuple of int
        For every residue of the sequence, its residue number in the
        structure the template was read from, or ADDED_RESIDUE (-1) for
        residues that were added to it. Empty for a template that was not
        read from a structure.
    """

    sequence: str
    rigid_groups: tuple[RigidGroup, ...]
    residue_numbers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Check the sequence and that the rigid groups fit it."""
        _check_sequence(self.sequence, "the sequence of a StructureTemplate")
        if len(self.sequence) > configs.MAX_SEQUENCE_LENGTH:
            raise ValueError(
                f"the sequence has {len(self.sequence)} residues; STARLING can generate at most "
                f"{configs.MAX_SEQUENCE_LENGTH}"
            )
        groups = tuple(validate_rigid_groups(self.rigid_groups, len(self.sequence)))
        if not groups:
            raise ValueError("a StructureTemplate needs at least one rigid group")
        if self.residue_numbers and len(self.residue_numbers) != len(self.sequence):
            raise ValueError("residue_numbers must have one entry per residue of the sequence")
        object.__setattr__(self, "rigid_groups", groups)
        object.__setattr__(self, "residue_numbers", tuple(int(number) for number in self.residue_numbers))

    def structured_residues(self) -> np.ndarray:
        """
        Indices of the residues that are in a rigid group.

        Returns
        -------
        np.ndarray
            0-based indices into sequence, increasing.
        """
        return np.sort(np.concatenate([group.indices for group in self.rigid_groups]))

    def disordered_regions(self) -> list[tuple[int, int]]:
        """
        The runs of residues that are in no rigid group.

        Returns
        -------
        list of (int, int)
            Each disordered region as (start, end) indices into sequence,
            0-based with end exclusive, from the N-terminus.
        """
        disordered = np.ones(len(self.sequence), dtype=bool)
        disordered[self.structured_residues()] = False
        # pad with False so every region has a start and an end to find
        padded = np.concatenate(([False], disordered, [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        return [(int(start), int(end)) for start, end in zip(changes[::2], changes[1::2])]

    def index_of(self, residue_number: int) -> int:
        """
        Where a residue of the original structure sits in the sequence.

        Parameters
        ----------
        residue_number : int
            Residue number in the structure the template was read from.

        Returns
        -------
        int
            The residue's 0-based index in sequence.

        Raises
        ------
        ValueError
            If the template was not read from a structure, or the structure
            has no residue with that number.
        """
        if residue_number == ADDED_RESIDUE or residue_number not in self.residue_numbers:
            raise ValueError(f"the template has no residue numbered {residue_number} from its structure")
        return self.residue_numbers.index(residue_number)


def _read_chain(pdb_path: str | os.PathLike[str], chain: str | None) -> tuple[list[int], str, np.ndarray]:
    """
    Read the residue numbers, sequence and C-alpha coordinates of one chain.

    Parameters
    ----------
    pdb_path : str or os.PathLike
        Path to a PDB file. Only its first model is read.
    chain : str or None
        Chain identifier. None is allowed only if the file holds a single
        protein chain.

    Returns
    -------
    tuple
        [0] list of int: residue number of each residue, as in the file.
        [1] str: the chain's sequence in one-letter codes.
        [2] np.ndarray: C-alpha coordinates in Angstroms, shape (n, 3).

    Raises
    ------
    ValueError
        If the chain cannot be picked out, has a non-standard residue or a
        residue with no C-alpha atom, or its residue numbers do not increase.
    """
    import mdtraj as md

    with warnings.catch_warnings():
        # mdtraj warns about unit cells and unknown elements, neither of which matter here
        warnings.simplefilter("ignore")
        trajectory = md.load(os.fspath(pdb_path))
    topology = trajectory.topology

    # water and ligands often carry a protein chain's identifier, so a chain is
    # every residue with that identifier that has a C-alpha (carbon) atom
    with_alpha_carbon: dict[str, list[tuple[int, str, int]]] = {}
    for residue in topology.residues:
        alpha_carbons = [atom for atom in residue.atoms if atom.name == "CA" and atom.element.symbol == "C"]
        if alpha_carbons:
            chain_id = residue.chain.chain_id or ""
            with_alpha_carbon.setdefault(chain_id, []).append((residue.resSeq, residue.name, alpha_carbons[0].index))

    if not with_alpha_carbon:
        raise ValueError(f"{pdb_path} has no residues with a C-alpha atom")
    if chain is None:
        if len(with_alpha_carbon) > 1:
            raise ValueError(f"{pdb_path} has chains {sorted(with_alpha_carbon)}; say which one to use with chain=...")
        chain = next(iter(with_alpha_carbon))
    if chain not in with_alpha_carbon:
        raise ValueError(f"{pdb_path} has no chain {chain!r}; its chains are {sorted(with_alpha_carbon)}")

    residues = with_alpha_carbon[chain]
    non_standard = [f"{name}{number}" for number, name, _ in residues if name not in THREE_TO_ONE]
    if non_standard:
        raise ValueError(
            f"chain {chain!r} of {pdb_path} has non-standard residue(s) {non_standard}; replace them with standard "
            "amino acids first"
        )
    numbers = [number for number, _, _ in residues]
    if any(later <= earlier for earlier, later in zip(numbers, numbers[1:])):
        raise ValueError(
            f"the residue numbers of chain {chain!r} of {pdb_path} do not increase along the chain (insertion codes "
            "are not supported); renumber the residues first"
        )

    sequence = "".join(THREE_TO_ONE[name] for _, name, _ in residues)
    coordinates = trajectory.xyz[0, [index for _, _, index in residues]].astype(np.float64)
    return numbers, sequence, coordinates * configs.CONVERT_ANGSTROM_TO_NM


def _domain_of_each_residue(numbers: Sequence[int], domains: Sequence[tuple[int, int]] | None) -> np.ndarray:
    """
    Say which rigid domain every residue of the structure is in.

    Parameters
    ----------
    numbers : sequence of int
        Residue number of each residue of the structure.
    domains : sequence of (int, int) or None
        Each domain as (first, last) residue numbers, both included. None
        makes the whole structure one domain.

    Returns
    -------
    np.ndarray
        Integer array with one entry per residue: the index of its domain,
        or -1 for residues in no domain (which are treated as disordered).

    Raises
    ------
    ValueError
        If a domain is not a (first, last) pair with first <= last, domains
        overlap, or a domain holds fewer than MIN_RIGID_GROUP_RESIDUES
        residues of the structure.
    """
    residue_numbers = np.asarray(numbers)
    if domains is None:
        return np.zeros(len(residue_numbers), dtype=np.int64)

    domain_of = np.full(len(residue_numbers), -1, dtype=np.int64)
    for domain_index, domain in enumerate(domains):
        if len(domain) != 2 or domain[0] > domain[1]:
            raise ValueError(
                f"a domain must be a (first, last) pair of residue numbers with first <= last, got {domain!r}"
            )
        inside = (residue_numbers >= domain[0]) & (residue_numbers <= domain[1])
        if (domain_of[inside] >= 0).any():
            raise ValueError(f"domain {tuple(domain)} overlaps another domain")
        if inside.sum() < MIN_RIGID_GROUP_RESIDUES:
            raise ValueError(
                f"domain {tuple(domain)} holds {int(inside.sum())} residue(s) of the structure; a domain needs at "
                f"least {MIN_RIGID_GROUP_RESIDUES}"
            )
        domain_of[inside] = domain_index
    return domain_of


def structure_template_from_pdb(
    pdb_path: str | os.PathLike[str],
    chain: str | None = None,
    n_terminal: str = "",
    c_terminal: str = "",
    loops: Mapping[int, str] | None = None,
    domains: Sequence[tuple[int, int]] | None = None,
) -> StructureTemplate:
    """
    Build a StructureTemplate from one chain of a PDB file (EXPERIMENTAL).

    Templates are for starling.inference.constraints.StructureConstraint,
    which is experimental; see the warning there. The chain's residues keep their sequence and their C-alpha coordinates,
    and disordered residues can be added to them: tails at either end, and
    loops between any two residues.

    Parameters
    ----------
    pdb_path : str or os.PathLike
        Path to a PDB file. Its first model is used, and only C-alpha atoms
        are read.
    chain : str, optional
        Identifier of the chain to use. Needed only if the file holds more
        than one protein chain. Default None.
    n_terminal : str, optional
        Sequence of a disordered tail to add before the chain's first
        residue. Default "" (no tail).
    c_terminal : str, optional
        Sequence of a disordered tail to add after the chain's last
        residue. Default "" (no tail).
    loops : mapping of int to str, optional
        Disordered loops to add, as {residue number: sequence}: the loop is
        put between the residue with that number (as numbered in the PDB
        file) and the next residue of the chain. Where the structure has
        residues missing, the loop's sequence is the missing residues, and
        must be given. Default None (no loops).
    domains : sequence of (int, int), optional
        The folded domains of the chain, each as (first, last) residue
        numbers as in the PDB file, both included. Each domain is held
        rigid on its own, so domains can move relative to one another, and
        residues of the chain outside every domain keep their place in the
        sequence but are treated as disordered. Default None: the whole
        chain is one rigid body.

    Returns
    -------
    StructureTemplate
        The full sequence, with one rigid group per domain.

    Raises
    ------
    ValueError
        If the chain cannot be read (see _read_chain), an added sequence is
        not made of canonical amino acids, a loop is asked for after a
        residue the chain does not have or after its last residue, two
        consecutive residues are too far apart to be bonded and no loop is
        given between them, a domain is not valid (see
        _domain_of_each_residue), or the full sequence is longer than
        STARLING can generate.
    """
    numbers, chain_sequence, coordinates = _read_chain(pdb_path, chain)
    _check_sequence(n_terminal, "n_terminal")
    _check_sequence(c_terminal, "c_terminal")

    loop_sequences = dict(loops or {})
    for number, loop_sequence in loop_sequences.items():
        _check_sequence(loop_sequence, f"the loop after residue {number}")
        if number not in numbers:
            raise ValueError(f"a loop was asked for after residue {number}, which the chain does not have")
        if number == numbers[-1]:
            raise ValueError(
                f"residue {number} is the last residue of the chain; add residues after it with c_terminal, not loops"
            )

    domain_of = _domain_of_each_residue(numbers, domains)

    # walk along the chain, adding each residue and whatever follows it
    sequence = n_terminal
    residue_numbers = [ADDED_RESIDUE] * len(n_terminal)
    index_in_sequence = np.zeros(len(numbers), dtype=np.int64)
    for position, number in enumerate(numbers):
        index_in_sequence[position] = len(sequence)
        sequence += chain_sequence[position]
        residue_numbers.append(number)

        if position == len(numbers) - 1:
            break
        loop_sequence = loop_sequences.get(number, "")
        gap = float(np.linalg.norm(coordinates[position + 1] - coordinates[position]))
        if gap > MAX_BONDED_CA_DISTANCE and not loop_sequence:
            raise ValueError(
                f"residues {number} and {numbers[position + 1]} are {gap:.1f} A apart, too far to be bonded, so "
                f"residues are missing between them. Give their sequence with loops={{{number}: '...'}}."
            )
        sequence += loop_sequence
        residue_numbers.extend([ADDED_RESIDUE] * len(loop_sequence))

    sequence += c_terminal
    residue_numbers.extend([ADDED_RESIDUE] * len(c_terminal))

    rigid_groups = []
    for domain_index in range(int(domain_of.max()) + 1):
        members = domain_of == domain_index
        rigid_groups.append(RigidGroup(index_in_sequence[members], coordinates[members]))

    return StructureTemplate(sequence, tuple(rigid_groups), tuple(residue_numbers))
