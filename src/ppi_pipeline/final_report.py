"""Join model scores and analyses into the final TSVs and summary."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .foldx import scan_positions, scan_status
from .interface_recurrence import (
    interface_rows,
    summarize_interfaces,
)
from .process_af3 import af3_status, ensemble_models
from .records import load_records, load_table, module_columns, safe_float, write_tsv
from .score_models import classify_pairs, initial_models, load_metrics, reference_model

MODULE_FIELDS = "module_name module_type accession group gene_name protein_name start end length source_methods source_dbs source_names idr_source idr_index motif_start motif_end parent_start parent_end mean_binding sequence".split()
METRIC_FIELDS = "job_name msa_name module_name module_type accession group gene_name protein_name start end length seed dropout setting_label full_msa_name iptm ptm actifptm mean_interchain_pae module_plddt bait_id".split()
SCORE_FIELDS = "module_name module_length type group accession gene_name protein_name start end interpro_annotation median_actifptm mean_interchain_PAE mean_interface_PAE iPTM ipSAE pDockQ2 avg_idr_plddt num_candidate_interface num_nav_interface mean_pairwise_jaccard_nav mean_pairwise_jaccard_cand af3_afm_mean_jaccard_cand af3_afm_mean_jaccard_nav num_stable_residues idr_extension_trend idr_extension_max bait_id max_actifptm foldx_wt_interaction_energy foldx_mean_alanine_delta_binding_energy foldx_max_alanine_delta_binding_energy idr_extension_median_actifptm parent_interface_sasa parent_context_buried_sasa parent_context_buried_fraction parent_interface_exposure_status".split()
FOLDX_FIELDS = "bait_id module_name accession module_type setting_label variant_type residue wt_interaction_energy mutant_interaction_energy delta_binding_energy".split()
FINCHES_FIELDS = (
    "module_name accession group module_type bait_id method epsilon status".split()
)
EXPORTS = {
    "modules.tsv": MODULE_FIELDS,
    "model_metrics.tsv": METRIC_FIELDS,
    "module_score_table.tsv": SCORE_FIELDS,
    "foldx.tsv": FOLDX_FIELDS,
    "finches.tsv": FINCHES_FIELDS,
}


def grouped(rows, key="pair_id"):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def finite_mean(values):
    values = [safe_float(value) for value in values]
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else math.nan


def finite_median(values):
    values = [safe_float(value) for value in values]
    values = [value for value in values if math.isfinite(value)]
    return float(np.median(values)) if values else math.nan


def finite_max(values):
    values = [safe_float(value) for value in values]
    return max((value for value in values if math.isfinite(value)), default=math.nan)


def module_row(module, candidate):
    """Build one modules.tsv row from its Module and parent Candidate."""
    return {**module.metadata, **module_columns(module, candidate)}


def make_tables(config):
    """Join ModelMetrics, interfaces, FoldX, parent SASA and FINCHES into the output tables."""
    work = config["work_dir"]
    data = load_records(work)
    models = data["models"]
    metrics = load_metrics(work)
    missing = set(models) - set(metrics)
    if missing:
        raise ValueError(f"Missing model metrics: {sorted(missing)[:3]}")
    unknown = set(metrics) - set(models)
    if unknown:
        raise ValueError(f"Metrics refer to unknown models: {sorted(unknown)[:3]}")
    classify_pairs(data, models, metrics, config)
    interfaces = interface_rows(data, metrics)
    allowed = {
        pair.pair_id: scan_positions(
            data["constructs"][pair.base_construct_id],
            interfaces[pair.pair_id],
            float(config.get("recurrence_threshold", 0.6)),
        )
        for pair in data["pairs"].values()
    }
    mutations = [
        row
        for row in load_table(work, "foldx.tsv")
        if row["pair_id"] in data["pairs"]
        and (
            row["variant_type"] == "wildtype"
            or allowed[row["pair_id"]] is None
            or int(row["residue"]) in allowed[row["pair_id"]]
        )
    ]
    mutation_by_pair = grouped(mutations)
    exposures = {row["pair_id"]: row for row in load_table(work, "exposure.tsv")}
    contact_pae = {
        row["pair_id"]: safe_float(row["mean_interface_PAE"])
        for row in load_table(work, "contact_pae.tsv")
    }
    module_rows = {
        module.module_id: module_row(module, data["candidates"][module.parent_protein])
        for module in data["modules"].values()
    }
    bait_order = list(data["baits"])
    settings = ["s1_nodrop", "s2_drop", "s3_drop"]
    base = []
    scores = []
    summary = []
    for pair in data["pairs"].values():
        module = data["modules"][pair.module_id]
        metadata = module_rows[module.module_id]
        candidate = data["candidates"][module.parent_protein]
        initial = initial_models(pair, models)
        values = [metrics[m.model_id] for m in initial]
        associated = [models[mid] for mid in pair.model_ids]
        all_af3 = [model for model in associated if model.method == "af3"]
        af3 = ensemble_models(all_af3)
        af3_state = af3_status(all_af3, config.get("enable_af3", True))
        af3_ids = (
            {model.model_id for model in af3} if af3_state == "complete" else set()
        )
        contexts = [
            metrics[m.model_id].actifptm
            for m in associated
            if m.method == "afm" and m.construct_id != pair.base_construct_id
        ]
        for model, value in zip(initial, values):
            base.append(
                dict(
                    metadata,
                    job_name=metadata["module_name"] + "_" + model.setting_label,
                    msa_name=metadata["module_name"],
                    full_msa_name="full_" + candidate.uniprot_id,
                    seed=model.seed,
                    dropout=model.dropout,
                    setting_label=model.setting_label,
                    iptm=value.iptm,
                    ptm=value.ptm,
                    actifptm=value.actifptm,
                    mean_interchain_pae=value.interchain_pae,
                    module_plddt=value.avg_idr_plddt,
                    bait_id=pair.bait_id,
                )
            )
        score = dict(
            module_name=metadata["module_name"],
            module_length=metadata["length"],
            type=module.structure_type,
            group=metadata["group"],
            accession=candidate.uniprot_id,
            gene_name=candidate.gene_name,
            protein_name=metadata["protein_name"],
            start=module.final_interval[0],
            end=module.final_interval[1],
            interpro_annotation=module.interpro_annotation
            or metadata.get("source_dbs", ""),
            bait_id=pair.bait_id,
        )
        if values:
            score.update(
                median_actifptm=finite_median(v.actifptm for v in values),
                mean_interchain_PAE=finite_mean(v.interchain_pae for v in values),
                mean_interface_PAE=contact_pae.get(pair.pair_id, math.nan),
                iPTM=finite_median(v.iptm for v in values),
                avg_idr_plddt=finite_median(v.avg_idr_plddt for v in values),
                max_actifptm=finite_max(v.actifptm for v in values),
            )
            score.update(
                summarize_interfaces(
                    [
                        row
                        for row in interfaces[pair.pair_id]
                        if row["model_source"] != "af3" or row["model_id"] in af3_ids
                    ],
                    float(config.get("recurrence_threshold", 0.6)),
                )
            )
        rows = mutation_by_pair[pair.pair_id]
        wt = [row for row in rows if row["variant_type"] == "wildtype"]
        if len(wt) > 1:
            raise ValueError(f"Duplicate FoldX WT: {pair.pair_id}")
        alanine = [
            float(row["delta_binding_energy"])
            for row in rows
            if row["variant_type"] == "alanine"
        ]
        if wt:
            score["foldx_wt_interaction_energy"] = float(wt[0]["wt_interaction_energy"])
        if alanine:
            score.update(
                foldx_mean_alanine_delta_binding_energy=finite_mean(alanine),
                foldx_max_alanine_delta_binding_energy=max(alanine),
            )
        if contexts:
            score.update(
                idr_extension_median_actifptm=finite_median(contexts),
                idr_extension_max=finite_max(contexts),
                idr_extension_trend=finite_median(contexts)
                - score.get("median_actifptm", math.nan),
            )
        exposure = exposures.get(pair.pair_id, {})
        score.update(
            {key: value for key, value in exposure.items() if key.startswith("parent_")}
        )
        if not exposure:
            score["parent_interface_exposure_status"] = "not_run"
        if values:
            scores.append(score)
        selected = (
            reference_model(pair, models, metrics).model_id
            if values and pair.actifptm_pass is not None
            else ""
        )
        foldx_state = scan_status(
            rows,
            allowed[pair.pair_id],
            models[selected].setting_label if selected else None,
        )
        summary.append(
            dict(
                score,
                pair_id=pair.pair_id,
                module_id=pair.module_id,
                base_construct_id=pair.base_construct_id,
                selected_model_id=selected,
                topology_eligible=pair.topology_eligible,
                actifptm_pass=pair.actifptm_pass,
                status=pair.status,
                filter_reason=pair.filter_reason,
                reference_label=pair.reference_label,
                reference_scope=pair.reference_scope,
                n_afm_base_models=len(initial),
                n_af3_models=len(af3),
                n_context_models=len(contexts),
                af3_status=af3_state
                if all_af3 or pair.actifptm_pass
                else "not_eligible",
                foldx_status=foldx_state
                if rows or pair.actifptm_pass
                else "not_eligible",
            )
        )
    base.sort(
        key=lambda row: (
            row["group"] == "positive",
            bait_order.index(row["bait_id"]),
            settings.index(row["setting_label"]),
            row["job_name"],
            row["accession"],
        )
    )
    scores.sort(
        key=lambda row: (
            row["group"] == "positive",
            bait_order.index(row["bait_id"]),
            -safe_float(row["median_actifptm"]),
            -safe_float(row["iPTM"]),
            row["module_name"],
            row["accession"],
        )
    )
    order = {
        (r["accession"], r["bait_id"], r["module_name"]): i
        for i, r in enumerate(scores)
    }
    summary.sort(
        key=lambda r: order.get(
            (r["accession"], r["bait_id"], r["module_name"]), len(order)
        )
    )

    def identified(row):
        pair = data["pairs"][row["pair_id"]]
        meta = module_rows[pair.module_id]
        return dict(
            row,
            bait_id=pair.bait_id,
            module_name=meta["module_name"],
            accession=meta["accession"],
            module_type=meta["module_type"],
            group=meta["group"],
        )

    finches = [
        identified(row)
        for row in load_table(work, "finches.tsv")
        if row["pair_id"] in data["pairs"]
    ]
    return dict(
        zip(
            EXPORTS,
            [
                list(module_rows.values()),
                base,
                scores,
                [identified(r) for r in mutations],
                finches,
            ],
        )
    ), summary


def write_report(config: dict, plots=True):
    tables, summary = make_tables(config)
    results = config["results_dir"]
    results.mkdir(parents=True, exist_ok=True)
    for name, columns in EXPORTS.items():
        rows = [
            {
                key: (
                    ""
                    if value is None
                    or isinstance(value, float)
                    and not math.isfinite(value)
                    else value
                )
                for key, value in row.items()
            }
            for row in tables[name]
        ]
        if name == "module_score_table.tsv":
            # Use a blank count for no stable residues in the module score table;
            # the Pair summary records zero.
            for row in rows:
                if row.get("num_stable_residues") == 0:
                    row["num_stable_residues"] = ""
        write_tsv(results / name, rows, columns)
    fields = (
        SCORE_FIELDS
        + "pair_id module_id base_construct_id selected_model_id topology_eligible actifptm_pass status filter_reason reference_label reference_scope n_afm_base_models n_af3_models n_context_models af3_status foldx_status".split()
    )
    clean = [
        {
            key: (
                ""
                if value is None
                or isinstance(value, float)
                and not math.isfinite(value)
                else value
            )
            for key, value in row.items()
        }
        for row in summary
    ]
    write_tsv(results / "pair_summary.tsv", clean, fields)
    if plots:
        from .plots import make_figures

        make_figures(results, float(config.get("actifptm_threshold", 0.3)))
    return tables, summary


def compare_tables(actual: Path, expected: Path, rtol=1e-6, atol=1e-6) -> list[str]:
    """Compare TSV columns, rows and values, using the supplied numerical tolerances."""
    mismatches = []
    for name in EXPORTS:
        a = pd.read_csv(actual / name, sep="\t", keep_default_na=False, dtype=str)
        e = pd.read_csv(expected / name, sep="\t", keep_default_na=False, dtype=str)
        if list(a) != list(e) or len(a) != len(e):
            mismatches.append(f"{name}: shape/schema {a.shape} versus {e.shape}")
            continue
        for column in e:
            different = a[column] != e[column]
            if not different.any():
                continue
            av = pd.to_numeric(a[column], errors="coerce")
            ev = pd.to_numeric(e[column], errors="coerce")
            comparable = av.notna() & ev.notna()
            equivalent = comparable & np.isclose(
                av, ev, rtol=rtol, atol=atol, equal_nan=False
            )
            bad = different & ~equivalent
            if bad.any():
                indices = list(e.index[bad][:5])
                mismatches.append(
                    f"{name}.{column}: {int(bad.sum())} mismatches; rows {indices}; actual {[a.loc[i, column] for i in indices]}; expected {[e.loc[i, column] for i in indices]}"
                )
    return mismatches
