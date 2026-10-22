"""Run input preparation, MSAs/modeling, CPU analyses and final reporting."""

from __future__ import annotations

import logging
import math

from .identify_modules import prepare_topology, topology_eligibility
from .process_inputs import (
    apply_references,
    input_identity,
    prepare_inputs,
    prepare_parent_structures,
)
from .records import (
    build_pairs,
    load_records,
    read_json,
    save_records,
    validate_models,
    validate_records,
    write_json,
    write_tsv,
)

LOG = logging.getLogger(__name__)


def validate_config(config):
    required = [
        "candidates_tsv",
        "baits_json",
        "work_dir",
        "results_dir",
        "colabfold",
        "runtime",
        "module_identification",
    ]
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"Missing configuration keys: {missing}")
    if config["work_dir"] == config["results_dir"]:
        raise ValueError("work_dir and results_dir must be distinct")
    for name, default in [("actifptm_threshold", 0.3), ("recurrence_threshold", 0.6)]:
        value = float(config.get(name, default))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and between zero and one")
    cutoff = float(config.get("interface_cutoff", 5))
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("interface_cutoff must be a positive finite distance in Å")


def reconcile_settings(config, data, models):
    """Compare analysis settings and remove affected results when their inputs changed."""

    work = config["work_dir"]
    path = work / "science_settings.json"
    current = dict(
        afm={
            key: value for key, value in config["colabfold"].items() if key != "binary"
        },
        modules=config["module_identification"],
        interface_cutoff=config.get("interface_cutoff", 5),
        recurrence=config.get("recurrence_threshold", 0.6),
        parents=parent_inputs(config, data),
    )
    if path.is_file():
        previous = read_json(path)
        if previous["modules"] != current["modules"]:
            raise ValueError(
                "Module identification parameters changed for a frozen catalog. Reconstruct and review module/construct differences in a separate work_dir; existing MSAs and predictions remain available for validated reuse."
            )
        if {
            key: value for key, value in previous["afm"].items() if key != "binary"
        } != current["afm"]:
            invalidate_pairs(
                config,
                data,
                models,
                data["pairs"],
                methods=("afm",),
                reason="AF-M parameters changed",
            )
        if previous["interface_cutoff"] != current["interface_cutoff"]:
            from .score_models import clear_results

            clear_results(work)
            for name in ["contact_pae.tsv", "exposure.tsv"]:
                if (work / name).exists():
                    write_tsv(work / name, [])
        elif previous["recurrence"] != current["recurrence"]:
            if (work / "exposure.tsv").exists():
                write_tsv(work / "exposure.tsv", [])
    if path.is_file() and "parents" in previous:
        for accession, identity in current["parents"].items():
            if previous["parents"].get(accession) == identity:
                continue
            if accession.startswith("bait:"):
                bait_id = accession.removeprefix("bait:")
                affected = {
                    p.pair_id for p in data["pairs"].values() if p.bait_id == bait_id
                }
                clear_pair_analyses(work, affected, ("finches.tsv",))
            else:
                affected = {
                    p.pair_id
                    for p in data["pairs"].values()
                    if data["modules"][p.module_id].parent_protein == accession
                }
                clear_pair_analyses(work, affected, ("exposure.tsv",))
                domains = {
                    pid
                    for pid in affected
                    if data["modules"][data["pairs"][pid].module_id].structure_type
                    == "domain"
                }
                clear_pair_analyses(work, domains, ("finches.tsv",))
    write_json(path, current)


def run(config):
    from . import (
        burial,
        finches,
        foldx,
        interface_recurrence,
        process_af3,
        process_msas,
        run_afm,
        run_extensions,
        score_models,
    )
    from .final_report import write_report

    validate_config(config)
    data, invalidated, identity = prepare_records(config)
    work = config["work_dir"]
    models = data["models"]
    if invalidated:
        invalidate_pairs(config, data, models, invalidated, sequence_changed=True)
    reconcile_settings(config, data, models)
    changed, msa_rows = process_msas.changed_inputs(config, data, models)
    if changed:
        invalidate_pairs(
            config,
            data,
            models,
            changed,
            methods=("afm",),
            reason="Full-sequence MSA changed",
        )
    write_tsv(work / "msa_inputs.tsv", msa_rows, process_msas.MSA_FIELDS)
    validate_models(data, models)
    score_models.validate_model_artifacts(models, work, data)
    save_records(work, data, identity)
    run_afm.run_initial(config, data, models)
    metrics = score_models.collect_model_metrics(work, data, models)
    score_models.classify_pairs(data, models, metrics, config)
    if config.get("enable_af3", True):
        process_af3.export_jobs(config, data, models)
    run_extensions.run_pending(config, data, models)
    if config.get("enable_af3", True):
        process_af3.import_downloads(config, data, models)
    metrics = score_models.collect_model_metrics(work, data, models)
    score_models.analyze_models(config, data, models, metrics)
    interfaces = interface_recurrence.interface_rows(data, metrics)
    foldx.analyze_pairs(config, data, models, metrics, interfaces)
    burial.analyze_pairs(config, data, interfaces)
    finches.analyze_pairs(config, data)
    validate_models(data, models)
    save_records(work, data)
    changed, msa_rows = process_msas.changed_inputs(config, data, models)
    if changed:
        raise ValueError(f"MSA inputs changed during execution: {sorted(changed)}")
    write_tsv(work / "msa_inputs.tsv", msa_rows, process_msas.MSA_FIELDS)
    settings = read_json(work / "science_settings.json")
    settings["parents"] = parent_inputs(config, data)
    write_json(work / "science_settings.json", settings)
    write_json(work / "resolved_config.json", config)
    tables, summary = write_report(config)
    LOG.info("REPORT %s; %d pairs", config["results_dir"], len(summary))
    return tables, summary


def prepare_records(config):
    """Load saved records or prepare the candidates, baits, modules and pairs from inputs."""
    from . import identify_modules

    work = config["work_dir"]
    work.mkdir(parents=True, exist_ok=True)
    identity = input_identity(config)
    affected = set()
    if (work / "records.json").is_file():
        data = load_records(work)
        previous = read_json(work / "records.json").get("input_identity")
        LOG.info("SKIP (cached) canonical records and constructs")
        if previous != identity:
            refreshed = prepare_inputs(config, data["candidates"])
            old = set(data["candidates"])
            current = set(refreshed["candidates"])
            changed_baits = {
                key
                for key, bait in data["baits"].items()
                if key not in refreshed["baits"]
                or (bait.uniprot_id, bait.sequence)
                != (
                    refreshed["baits"][key].uniprot_id,
                    refreshed["baits"][key].sequence,
                )
            }
            annotated_baits = {
                key
                for key, bait in data["baits"].items()
                if key in refreshed["baits"] and bait != refreshed["baits"][key]
            }
            clear_pair_analyses(
                work,
                {
                    p.pair_id
                    for p in data["pairs"].values()
                    if p.bait_id in annotated_baits
                },
                ("finches.tsv",),
            )
            for pair in data["pairs"].values():
                if pair.bait_id in annotated_baits:
                    pair.topology_eligible = None
            affected = {
                pair.pair_id
                for pair in data["pairs"].values()
                if pair.bait_id in changed_baits
                or data["modules"][pair.module_id].parent_protein not in current
            }
            for key in old & current:
                existing, new = data["candidates"][key], refreshed["candidates"][key]
                existing.metadata = new.metadata
                existing.gene_name = new.gene_name
            for key in old - current:
                del data["candidates"][key]
            data["modules"] = {
                key: m
                for key, m in data["modules"].items()
                if m.parent_protein in current
            }
            data["constructs"] = {
                key: c
                for key, c in data["constructs"].items()
                if c.module_id in data["modules"]
            }
            data["pairs"] = {
                key: p
                for key, p in data["pairs"].items()
                if p.module_id in data["modules"] and p.bait_id in refreshed["baits"]
            }
            data["baits"] = refreshed["baits"]
            if current - old:
                added = {key: refreshed["candidates"][key] for key in current - old}
                new = dict(refreshed, candidates=added)
                prepare_topology(config, new)
                prepare_parent_structures(config, new)
                annotations = identify_modules.discover_annotations(config, new)
                modules, constructs = identify_modules.call_modules(
                    added, annotations, config["module_identification"]
                )
                data["candidates"].update(added)
                data["modules"].update(modules)
                data["constructs"].update(constructs)
            for key, pair in build_pairs(data["baits"], data["modules"]).items():
                if key not in data["pairs"]:
                    data["pairs"][key] = pair
    else:
        data = prepare_inputs(config)
        prepare_topology(config, data)
        prepare_parent_structures(config, data)
        annotations = identify_modules.discover_annotations(config, data)
        data["modules"], data["constructs"] = identify_modules.call_modules(
            data["candidates"], annotations, config["module_identification"]
        )
        data["pairs"] = build_pairs(data["baits"], data["modules"])
    data.setdefault("models", {})
    apply_references(config, data)
    if config.get("filter_topology") or config.get("deeptmhmm", {}).get("enabled"):
        missing = {
            key: candidate
            for key, candidate in data["candidates"].items()
            if not candidate.topology
        }
        if missing:
            prepare_topology(config, dict(data, candidates=missing))
        for pair in data["pairs"].values():
            module = data["modules"][pair.module_id]
            pair.topology_eligible = topology_eligibility(
                data["baits"][pair.bait_id],
                module,
                data["candidates"][module.parent_protein],
            )
    validate_records(data)
    return data, affected, identity


def invalidate_pairs(
    config,
    data,
    models,
    pair_ids,
    methods=("afm", "af3"),
    reason="input change",
    sequence_changed=False,
):
    """Remove affected Model links, metrics and dependent analyses after an input change."""
    from .records import load_table

    work = config["work_dir"]
    pair_ids = set(pair_ids)
    if not pair_ids:
        return
    LOG.info(
        "RUN invalidation %s: %d pairs, methods=%s", reason, len(pair_ids), methods
    )
    tables = [
        "foldx.tsv",
        "exposure.tsv",
        "contact_pae.tsv",
        "model_metrics.tsv",
    ]
    if sequence_changed:
        tables.append("finches.tsv")
    removed = {
        mid
        for mid, model in models.items()
        if model.pair_id in pair_ids and model.method in methods
    }
    for mid in removed:
        del models[mid]
    for pair in data["pairs"].values():
        pair.model_ids = [mid for mid in pair.model_ids if mid not in removed]
        if pair.pair_id in pair_ids and "afm" in methods:
            pair.actifptm_pass = None
            pair.status = "incomplete"
            pair.filter_reason = "incomplete_initial_settings"
    for name in tables:
        if not (work / name).is_file():
            continue
        rows = load_table(work, name)
        if name == "model_metrics.tsv":
            rows = [row for row in rows if row["model_id"] not in removed]
        elif name == "finches.tsv":
            rows = [row for row in rows if row["pair_id"] not in pair_ids]
        elif name in {
            "foldx.tsv",
            "exposure.tsv",
            "contact_pae.tsv",
        }:
            if "afm" in methods:
                rows = [row for row in rows if row["pair_id"] not in pair_ids]
        write_tsv(work / name, rows)
    data["models"] = models
    save_records(work, data)


def clear_pair_analyses(work, pair_ids, names):
    """Remove only analysis rows whose actual inputs changed."""
    from .records import load_table

    if not pair_ids:
        return
    for name in names:
        path = work / name
        if path.is_file():
            rows = load_table(work, name)
            retained = [row for row in rows if row["pair_id"] not in pair_ids]
            if len(retained) != len(rows):
                write_tsv(path, retained)


def parent_inputs(config, data):
    """Track parent files used by SASA and FINCHES in the existing settings file."""
    paths = {
        candidate.uniprot_id: candidate.structure_path
        for candidate in data["candidates"].values()
    }
    paths.update(
        {
            f"bait:{bait.bait_id}": config["work_dir"]
            / "bait_parents"
            / f"{bait.uniprot_id}.pdb"
            for bait in data["baits"].values()
            if bait.structure_type == "domain"
        }
    )
    return {
        key: dict(
            path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns
        )
        if path is not None and path.is_file()
        else None
        for key, path in paths.items()
    }
