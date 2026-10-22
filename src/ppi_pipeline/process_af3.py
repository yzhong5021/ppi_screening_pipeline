"""Write AlphaFold Server JSON requests and import AF3 structures/confidence files.

Create AF3 Model objects for their module–bait pair, seed and sample."""

from __future__ import annotations

import logging
import re

from .records import Model, read_tsv, save_records, write_json, write_tsv
from .score_models import analyze_structure, validate_chains

LOG = logging.getLogger(__name__)
SEEDS = (101, 202, 303)


def ensemble_models(models):
    """Use a complete older ensemble, otherwise one sample (0) per seed."""
    keys = [(model.seed, model.sample_index) for model in models]
    if len(keys) != len(set(keys)) or any(
        seed not in SEEDS or sample not in range(5) for seed, sample in keys
    ):
        raise ValueError("Duplicate or unsupported AF3 seed/sample identity")
    if set(keys) == {(seed, sample) for seed in SEEDS for sample in range(5)}:
        return list(models)
    return [model for model in models if model.sample_index == 0]


def af3_status(models, enabled=True):
    if not models:
        return "awaiting_results" if enabled else "not_requested"
    selected = ensemble_models(models)
    return (
        "complete" if {model.seed for model in selected} == set(SEEDS) else "incomplete"
    )


def export_jobs(config, data, models):
    """Write submission JSON lists grouped by bait and seed, plus the job mapping TSV."""
    directory = config["work_dir"] / "af3_submissions"
    jobs = []
    payloads = {}
    completed = {
        (m.pair_id, m.construct_id, m.seed)
        for m in models.values()
        if m.method == "af3" and m.sample_index == 0
    }
    for pair in data["pairs"].values():
        if pair.actifptm_pass is not True:
            continue
        construct = data["constructs"][pair.base_construct_id]
        bait = data["baits"][pair.bait_id]
        for index, seed in enumerate(SEEDS, 1):
            if (pair.pair_id, pair.base_construct_id, seed) in completed:
                continue
            job_name = f"{pair.pair_id}_af3_s{index}"
            payload = dict(
                name=job_name,
                modelSeeds=[seed],
                sequences=[
                    {"proteinChain": {"sequence": bait.sequence, "count": 1}},
                    {"proteinChain": {"sequence": construct.sequence, "count": 1}},
                ],
            )
            path = directory / f"{pair.bait_id}_seed_{seed}.json"
            payloads.setdefault(path, []).append(payload)
            jobs.append(
                dict(
                    pair_id=pair.pair_id,
                    construct_id=construct.construct_id,
                    job_name=job_name,
                    seed=seed,
                    server_json=str(path),
                )
            )
    for path, payload in payloads.items():
        write_json(path, payload)
    path = config["work_dir"] / "af3_jobs.tsv"
    previous = read_tsv(path) if path.exists() else []
    by_job = {row["job_name"]: row for row in previous}
    by_job.update({row["job_name"]: row for row in jobs})
    write_tsv(
        path,
        by_job.values(),
        ["pair_id", "construct_id", "job_name", "seed", "server_json"],
    )
    return jobs


def import_downloads(config, data, models):
    """Validate downloaded AF3 chains/confidences and save Models and ModelMetrics."""
    directory = config.get("af3_results_dir")
    if directory is None or not directory.is_dir():
        return []
    job_path = config["work_dir"] / "af3_jobs.tsv"
    jobs = read_tsv(job_path) if job_path.exists() else []
    registry = {row["job_name"].lower().removeprefix("fold_"): row for row in jobs}
    added = []
    from .records import ModelMetrics
    from .score_models import interface_result, load_metrics, save_metrics

    metrics = load_metrics(config["work_dir"])
    try:
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in {".pdb", ".cif"}:
                continue
            native_seed = None
            match = re.fullmatch(r"(.+)_model_(\d+)", path.stem)
            if match is None:
                if path.name == "model.cif" and re.fullmatch(
                    r"seed-\d+_sample-\d+", path.parent.name
                ):
                    job_name = path.parent.parent.name
                    native_seed = int(
                        path.parent.name.split("_")[0].removeprefix("seed-")
                    )
                    sample = int(path.parent.name.split("_sample-")[1])
                    confidence = path.with_name("confidences.json")
                else:
                    raise ValueError(f"Unrecognized AF3 structure name: {path}")
            else:
                job_name, sample = match.group(1), int(match.group(2))
                confidence = path.with_name(f"{job_name}_full_data_{sample}.json")
            job = registry.get(job_name.lower().removeprefix("fold_"))
            if job is None:
                raise ValueError(f"AF3 download has no submission mapping: {path}")
            if not confidence.is_file():
                raise FileNotFoundError(f"Missing AF3 confidence: {confidence}")
            pair = data["pairs"][job["pair_id"]]
            construct = data["constructs"][job["construct_id"]]
            seed = int(job["seed"])
            if (
                seed not in SEEDS
                or sample not in range(5)
                or (native_seed is not None and native_seed != seed)
            ):
                raise ValueError(f"AF3 seed/sample disagrees with submission: {path}")
            model_id = (
                f"{pair.pair_id}::{construct.construct_id}::af3::{seed}::{sample}"
            )
            if model_id in models:
                LOG.info("SKIP (cached) AF3 %s", model_id)
                continue
            bait = data["baits"][pair.bait_id]
            validate_chains(path, bait.sequence, construct.sequence)
            from .score_models import confidence_metrics, read_confidence

            payload = read_confidence(confidence, "af3")

            values = confidence_metrics(
                payload, len(bait.sequence), len(construct.sequence)
            )
            import math

            if not all(math.isfinite(values[key]) for key in ["iptm", "ptm"]):
                raise ValueError(f"Nonfinite AF3 confidence scores: {path}")
            model = Model(
                model_id,
                pair.pair_id,
                construct.construct_id,
                "af3",
                seed,
                sample,
                None,
                path.resolve(),
                confidence.resolve(),
                run_id="server",
                run_config_path=config["config_path"],
            )
            row, contacts = analyze_structure(
                path, payload, float(config.get("interface_cutoff", 5))
            )
            metrics[model_id] = interface_result(
                ModelMetrics(
                    model_id,
                    values["actifptm"],
                    values["iptm"],
                    values["ptm"],
                    interchain_pae=values["mean_interchain_pae"],
                    avg_idr_plddt=values["module_plddt"],
                ),
                row,
            )
            models[model_id] = model
            pair.model_ids.append(model_id)
            added.append(model)
    finally:
        if added:
            work = config["work_dir"]
            data["models"] = models
            save_records(work, data)
            save_metrics(work, metrics)
    return added
