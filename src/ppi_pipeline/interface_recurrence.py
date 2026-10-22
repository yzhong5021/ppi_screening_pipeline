"""Compare scored AF-M/AF3 interfaces and calculate Jaccard and recurrence.

Compare interfaces within AF-M seeds, within AF3 samples and between AF-M/AF3.
Use base AF-M recurrence to select candidate residues for FoldX and parent SASA."""

from __future__ import annotations

import itertools
import logging
import math

import numpy as np

from .records import residue_list

LOG = logging.getLogger(__name__)


def recurrent_residues(rows: list[dict], threshold: float = 0.6) -> list[int]:
    """Return candidate residues present in the required fraction of base AF-M interfaces."""
    selected = [row for row in rows if row.get("model_source") == "af2_multimer"]
    if not selected:
        return []
    counts = {}
    for row in selected:
        for residue in residue_list(row.get("candidate_residues")):
            counts[residue] = counts.get(residue, 0) + 1
    return sorted(
        residue
        for residue, count in counts.items()
        if count / len(selected) >= threshold
    )


def summarize_interfaces(rows: list[dict], threshold: float = 0.6) -> dict:
    """Summarize AF-M scores and within-/between-method interface Jaccard scores."""
    from .records import safe_float

    afm = [row for row in rows if row["model_source"] == "af2_multimer"]
    af3 = [row for row in rows if row["model_source"] == "af3"]
    if not afm:
        return {}
    candidate = [residue_list(row["candidate_residues"]) for row in afm]
    bait = [residue_list(row["ctd_residues"]) for row in afm]

    def median(key):
        values = [safe_float(row.get(key)) for row in afm]
        finite = [value for value in values if math.isfinite(value)]
        return float(np.median(finite)) if finite else math.nan

    return dict(
        n_af2_multimer_models=len(afm),
        n_af3_models=len(af3),
        num_candidate_interface=median("n_candidate_interface_residues"),
        num_nav_interface=median("n_ctd_interface_residues"),
        mean_pairwise_jaccard_cand=mean_pairwise_jaccard(candidate),
        mean_pairwise_jaccard_nav=mean_pairwise_jaccard(bait),
        af3_afm_mean_jaccard_cand=mean_cross_jaccard(
            [residue_list(row["candidate_residues"]) for row in af3], candidate
        ),
        af3_afm_mean_jaccard_nav=mean_cross_jaccard(
            [residue_list(row["ctd_residues"]) for row in af3], bait
        ),
        ipSAE=median("ipsae"),
        pDockQ2=median("mean_chain_pdockq2"),
        num_stable_residues=len(recurrent_residues(afm, threshold)),
    )


def mean_pairwise_jaccard(sets: list[set[int]]) -> float:
    if len(sets) < 2:
        return float("nan")
    vals = []
    for a, b in itertools.combinations(sets, 2):
        union = a | b
        vals.append(1.0 if not union else len(a & b) / len(union))
    return float(np.mean(vals)) if vals else float("nan")


def mean_cross_jaccard(left_sets: list[set[int]], right_sets: list[set[int]]) -> float:
    """Return mean Jaccard over all pairs drawn from two model sources."""
    if not left_sets or not right_sets:
        return float("nan")
    values = []
    for left in left_sets:
        for right in right_sets:
            union = left | right
            values.append(1.0 if not union else len(left & right) / len(union))
    return float(np.mean(values)) if values else float("nan")


def interface_rows(data, metrics):
    """Group per-model residue lists by Pair for AF-M/AF3 interface comparisons."""
    from collections import defaultdict

    result = defaultdict(list)
    for model in data["models"].values():
        value = metrics.get(model.model_id)
        if value is None or value.candidate_interface_residues is None:
            continue
        pair = data["pairs"][model.pair_id]
        if any(
            pos > len(data["baits"][pair.bait_id].sequence)
            for pos in value.bait_interface_residues
        ) or any(
            pos > len(data["constructs"][model.construct_id].sequence)
            for pos in value.candidate_interface_residues
        ):
            raise ValueError(
                f"Interface residue outside modeled chain: {model.model_id}"
            )
        source = (
            "af3"
            if model.method == "af3"
            else "af2_multimer"
            if model.construct_id == pair.base_construct_id
            else "idr_extension"
        )
        result[model.pair_id].append(
            dict(
                model_id=model.model_id,
                model_source=source,
                ctd_residues=",".join(map(str, value.bait_interface_residues)),
                candidate_residues=",".join(
                    map(str, value.candidate_interface_residues)
                ),
                n_ctd_interface_residues=len(value.bait_interface_residues),
                n_candidate_interface_residues=len(value.candidate_interface_residues),
                ipsae=value.ipsae,
                mean_chain_pdockq2=value.pdockq2,
            )
        )
    return result
