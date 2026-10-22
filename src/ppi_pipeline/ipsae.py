"""Calculate ipSAE scores for pairwise AF model chain interactions. Derived from
Roland Dunbrack's ``ipsae.py`` script:
https://www.biorxiv.org/content/10.1101/2025.02.10.637595v2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser


def ptm_func(x: np.ndarray, d0: float | np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (x / d0) ** 2.0)


def calc_d0_array(lengths: np.ndarray) -> np.ndarray:
    lengths = np.maximum(26.0, np.asarray(lengths, dtype=float))
    return np.maximum(1.0, 1.24 * (lengths - 15.0) ** (1.0 / 3.0) - 1.8)


def parse_structure(path: Path):
    if path.suffix.lower() == ".cif":
        return MMCIFParser(QUIET=True).get_structure(path.stem, path)
    return PDBParser(QUIET=True).get_structure(path.stem, path)


def load_pae(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text())
    pae = payload.get("pae") or payload.get("predicted_aligned_error")
    if pae is None:
        raise ValueError(f"No PAE matrix found in {path}")
    arr = np.array(pae, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"PAE matrix is not 2D in {path}")
    return arr


def residue_chain_ids(structure) -> np.ndarray:
    model = next(structure.get_models())
    chain_ids = []
    for chain in model.get_chains():
        for residue in chain:
            if residue.id[0] == " " and "CA" in residue:
                chain_ids.append(chain.id)
    return np.array(chain_ids)


def asymmetric_ipsae(
    pae: np.ndarray,
    chain_ids: np.ndarray,
    chain_a: str,
    chain_b: str,
    pae_cutoff: float = 10.0,
) -> float:
    row_indices = np.where(chain_ids == chain_a)[0]
    col_indices = np.where(chain_ids == chain_b)[0]
    if row_indices.size == 0 or col_indices.size == 0:
        return float("nan")
    sub_pae = pae[np.ix_(row_indices, col_indices)]
    valid = sub_pae < pae_cutoff
    if not valid.any():
        return 0.0

    n0res = valid.sum(axis=1)
    d0res = calc_d0_array(n0res)
    by_residue = np.zeros(row_indices.size, dtype=float)
    for idx, valid_cols in enumerate(valid):
        if valid_cols.any():
            by_residue[idx] = float(
                ptm_func(sub_pae[idx, valid_cols], d0res[idx]).mean()
            )
    return float(by_residue.max())


def pair_ipsae(
    structure,
    pae: np.ndarray,
    chain_ids: tuple[str, str] = ("A", "B"),
    pae_cutoff: float = 10.0,
) -> float:
    residue_chains = residue_chain_ids(structure)
    if pae.shape[0] < residue_chains.size or pae.shape[1] < residue_chains.size:
        raise ValueError(
            f"PAE matrix shape {pae.shape} is smaller than structure residue count {residue_chains.size}"
        )
    pae = pae[: residue_chains.size, : residue_chains.size]
    score_ab = asymmetric_ipsae(
        pae, residue_chains, chain_ids[0], chain_ids[1], pae_cutoff=pae_cutoff
    )
    score_ba = asymmetric_ipsae(
        pae, residue_chains, chain_ids[1], chain_ids[0], pae_cutoff=pae_cutoff
    )
    values = [value for value in [score_ab, score_ba] if np.isfinite(value)]
    return float(max(values)) if values else float("nan")


def pair_ipsae_from_files(
    pae_path: Path,
    structure_path: Path,
    chain_ids: tuple[str, str] = ("A", "B"),
    pae_cutoff: float = 10.0,
) -> float:
    return pair_ipsae(
        parse_structure(structure_path),
        load_pae(pae_path),
        chain_ids=chain_ids,
        pae_cutoff=pae_cutoff,
    )
