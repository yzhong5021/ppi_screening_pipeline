"""pdockQ2 scores for bait–candidate complexes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from scipy.spatial.distance import cdist

_TINY = 1.0e-20


def sigmoid(x: float, L: float, x0: float, k: float, b: float) -> float:
    return float(L / (1.0 + np.exp(-k * (x - x0))) + b)


def calibration_for_cutoff(cutoff: float) -> list[float]:
    if cutoff <= 5:
        return [6.96234405e-01, 2.35483775e02, 2.25322970e-02, 2.88445245e-02]
    if cutoff <= 6:
        return [7.02605033e-01, 2.91749822e02, 2.70621128e-02, 2.25416051e-02]
    if cutoff <= 7:
        return [7.06385097e-01, 3.32456259e02, 2.97005237e-02, 2.24488132e-02]
    if cutoff <= 8:
        return [7.18442739e-01, 3.60791204e02, 3.01635944e-02, 2.04076969e-02]
    if cutoff <= 9:
        return [7.23328534e-01, 3.80036094e02, 3.06316084e-02, 1.98471192e-02]
    if cutoff <= 10:
        return [7.20293782e-01, 3.95627723e02, 3.15235037e-02, 2.37304238e-02]
    if cutoff <= 11:
        return [7.22015998e-01, 4.09095024e02, 3.11905555e-02, 2.59467513e-02]
    return [7.20555781e-01, 4.21033584e02, 3.09024241e-02, 2.88659629e-02]


def parse_structure(path: Path):
    if path.suffix.lower() == ".cif":
        return MMCIFParser(QUIET=True).get_structure(path.stem, path)
    return PDBParser(QUIET=True).get_structure(path.stem, path)


def _first_model(structure):
    return next(structure.get_models())


def _chain_payload(chain):
    residues = []
    atom_coords = []
    atom_residue_idx = []
    ca_plddt = []
    for residue in chain:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        residue_idx = len(residues)
        residues.append(residue)
        ca_plddt.append(float(residue["CA"].get_bfactor()))
        for atom in residue.get_atoms():
            atom_coords.append(atom.coord)
            atom_residue_idx.append(residue_idx)
    coords = (
        np.array(atom_coords, dtype=float)
        if atom_coords
        else np.empty((0, 3), dtype=float)
    )
    return {
        "id": chain.id,
        "residues": residues,
        "coords": coords,
        "atom_residue_idx": np.array(atom_residue_idx, dtype=int),
        "ca_plddt": np.array(ca_plddt, dtype=float),
    }


def chain_pdockq2_scores(
    structure, cutoff: float = 10.0, chain_ids: tuple[str, ...] | None = None
) -> dict[str, float]:
    """Return pdockQ2 scores for each selected chain.

    Score each selected chain against the other selected chains using their
    interface residue counts and pLDDT values.
    """
    selected = set(chain_ids) if chain_ids else None
    chains = [
        _chain_payload(chain)
        for chain in _first_model(structure).get_chains()
        if selected is None or chain.id in selected
    ]
    chains = [
        chain
        for chain in chains
        if len(chain["residues"]) > 0 and len(chain["coords"]) > 0
    ]
    if len(chains) < 2:
        return {}

    popt = calibration_for_cutoff(cutoff)
    chains_by_id = {chain["id"]: chain for chain in chains}
    scores: dict[str, float] = {}
    for chain in chains:
        self_interface: set[int] = set()
        other_interface: set[tuple[str, int]] = set()
        for other in chains:
            if other["id"] == chain["id"]:
                continue
            distances = cdist(chain["coords"], other["coords"])
            hit_self, hit_other = np.where(distances < cutoff)
            self_hits = set(chain["atom_residue_idx"][hit_self].tolist())
            other_hits = set(other["atom_residue_idx"][hit_other].tolist())
            self_interface.update(self_hits)
            other_interface.update((other["id"], idx) for idx in other_hits)

        interface_plddt = chain["ca_plddt"][sorted(self_interface)].tolist()
        interface_plddt.extend(
            chains_by_id[chain_id]["ca_plddt"][idx]
            for chain_id, idx in sorted(other_interface)
        )
        if_plddt = float(np.mean(interface_plddt)) if interface_plddt else 0.0
        n_interface_residues = len(self_interface) + len(other_interface)
        x = math.log(n_interface_residues + _TINY) * if_plddt
        scores[chain["id"]] = sigmoid(x, *popt)
    return scores


def mean_chain_pdockq2(
    path: Path, cutoff: float = 10.0, chain_ids: tuple[str, ...] = ("A", "B")
) -> float:
    scores = chain_pdockq2_scores(
        parse_structure(path), cutoff=cutoff, chain_ids=chain_ids
    )
    return float(np.mean(list(scores.values()))) if scores else float("nan")
