"""Run ColabFold on the available GPU and create AF-M Models.

Crop full paired MSAs to each Construct, run the agreed seed/dropout settings,
and retain validated structures and confidence files in one archive per batch.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .process_msas import crop_msa
from .records import (
    Model,
    ModelMetrics,
    atomic_text,
    fingerprint,
    read_json,
    save_records,
)
from .score_models import (
    INITIAL_SETTINGS,
    confidence_metrics,
    load_metrics,
    save_metrics,
    validate_chains,
)

LOG = logging.getLogger(__name__)


def model_identity(pair_id, construct_id, setting):
    return f"{pair_id}::{construct_id}::afm::{setting}::0"


def predict_parent(config, candidate):
    """Reuse a canonical parent structure or predict it with ColabFold."""
    from .process_inputs import pdb_sequence
    from .process_msas import parse_a3m, ungapped_aligned_sequence

    root = (
        config["work_dir"]
        / "parent_predictions"
        / f"{candidate.uniprot_id}_{fingerprint(candidate.sequence)[:12]}"
    )
    root.mkdir(parents=True, exist_ok=True)
    output, fasta = root / "parent.pdb", root / "input.fasta"
    if output.is_file():
        if pdb_sequence(output) != candidate.sequence:
            raise ValueError(f"Canonical monomer mismatch: {output}")
        return output
    atomic_text(fasta, f">{candidate.uniprot_id}\n{candidate.sequence}\n")
    binary = config["colabfold"]["binary"]
    with tempfile.TemporaryDirectory(
        prefix="ppi-parent-", dir=os.environ.get("SLURM_TMPDIR")
    ) as temporary:
        scratch = Path(temporary)
        msa_archive = root / "msa.tar.gz"
        if msa_archive.is_file():
            with tarfile.open(msa_archive) as archive:
                archive.extractall(scratch, filter="data")
        else:
            subprocess.run(
                [binary, str(fasta), str(scratch), "--msa-only", "--templates"],
                check=True,
            )
        alignments = list(scratch.glob("*.a3m"))
        templates = list(scratch.glob("*.pickle"))
        if len(alignments) != 1 or not any(p.stat().st_size for p in templates):
            raise ValueError("Incomplete parent MSA/template inputs")
        # Monomer A3Ms may omit the multimer lengths/cardinalities header.
        text = alignments[0].read_text()
        if not text.startswith("#"):
            text = f"#{candidate.length}\t1\n" + text
        _, _, entries = parse_a3m(text)
        if ungapped_aligned_sequence(entries[0][1]) != candidate.sequence:
            raise ValueError("Parent MSA query differs from the canonical sequence")
        if not msa_archive.is_file():
            temporary_archive = msa_archive.with_suffix(".tmp")
            with tarfile.open(temporary_archive, "w:gz") as archive:
                for path in alignments + templates:
                    archive.add(path, arcname=path.name)
            temporary_archive.replace(msa_archive)
        subprocess.run(
            [
                binary,
                str(fasta),
                str(scratch),
                "--model-type",
                "alphafold2_ptm",
                "--num-models",
                "5",
                "--num-recycle",
                "3",
                "--rank",
                "plddt",
                "--max-msa",
                "256:512",
                "--templates",
                "--amber",
                "--num-relax",
                "1",
            ],
            check=True,
            env={
                **os.environ,
                "JAX_PLATFORMS": "cuda",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            },
        )
        structures = sorted(scratch.glob("*_relaxed_rank_001*.pdb")) or sorted(
            scratch.glob("*_unrelaxed_rank_001*.pdb")
        )
        if len(structures) != 1 or pdb_sequence(structures[0]) != candidate.sequence:
            raise ValueError("Missing or noncanonical predicted parent structure")
        archive_path = root / "raw_outputs.tar.gz"
        with tarfile.open(archive_path.with_suffix(".tmp"), "w:gz") as archive:
            archive.add(scratch, arcname=".")
        archive_path.with_suffix(".tmp").replace(archive_path)
        shutil.copyfile(structures[0], output.with_suffix(".tmp"))
        output.with_suffix(".tmp").replace(output)
    return output


def run_models(config, data, models, msa_paths, stage="base", links=None):
    """Run missing base or context predictions sequentially on the caller's GPU."""
    data["models"] = models
    size = int(config["runtime"].get("batch_size", 16))
    if size < 1:
        raise ValueError("Batch size must be positive")
    for setting in INITIAL_SETTINGS if stage == "base" else ["s1_nodrop"]:
        seed, dropout = INITIAL_SETTINGS[setting]
        jobs = []
        for pair in data["pairs"].values():
            if (
                stage == "base"
                and config.get("filter_topology")
                and pair.topology_eligible is False
            ):
                continue
            if stage != "base" and pair.actifptm_pass is not True:
                continue
            for cid in pair.construct_ids:
                if (cid == pair.base_construct_id) != (stage == "base"):
                    continue
                if model_identity(pair.pair_id, cid, setting) in models:
                    continue
                if links and links.get((pair.pair_id, cid), (pair.pair_id, cid)) != (
                    pair.pair_id,
                    cid,
                ):
                    continue
                construct = data["constructs"][cid]
                candidate = data["candidates"][
                    data["modules"][pair.module_id].parent_protein
                ]
                bait = data["baits"][pair.bait_id]
                aliases = [
                    alias
                    for alias, representative in (links or {}).items()
                    if representative == (pair.pair_id, cid)
                ] or [(pair.pair_id, cid)]
                jobs.append(
                    dict(
                        job_name=f"job_{fingerprint((pair.pair_id, cid, setting))[:24]}",
                        aliases=aliases,
                        bait_sequence=bait.sequence,
                        candidate_sequence=candidate.sequence,
                        construct_sequence=construct.sequence,
                        interval=construct.interval,
                        msa_path=str(msa_paths[(candidate.uniprot_id, pair.bait_id)]),
                    )
                )
        jobs.sort(
            key=lambda row: (
                len(row["bait_sequence"]) + len(row["construct_sequence"]),
                row["job_name"],
            )
        )
        for start in range(0, len(jobs), size):
            batch = jobs[start : start + size]
            digests = {
                row["msa_path"]: fingerprint(Path(row["msa_path"]).read_text())
                for row in batch
            }
            identity = fingerprint(
                dict(
                    stage=stage,
                    setting=setting,
                    jobs=batch,
                    msa_digests=digests,
                    colabfold={
                        k: v for k, v in config["colabfold"].items() if k != "binary"
                    },
                )
            )[:20]
            archive = (
                config["work_dir"] / "afm" / f"{stage}_{setting}_{identity}.tar.gz"
            )
            with tempfile.TemporaryDirectory(
                prefix="ppi-afm-", dir=os.environ.get("SLURM_TMPDIR")
            ) as temporary:
                scratch = Path(temporary)
                inputs, output = scratch / "inputs", scratch / "output"
                inputs.mkdir()
                output.mkdir()
                if archive.is_file():
                    with tarfile.open(archive) as saved:
                        saved.extractall(output, filter="data")
                for row in batch:
                    structures = list(
                        output.glob(f"{row['job_name']}_unrelaxed_rank_001*.pdb")
                    )
                    scores = list(
                        output.glob(f"{row['job_name']}_scores_rank_001*.json")
                    )
                    if len(structures) == len(scores) == 1:
                        continue
                    text = Path(row["msa_path"]).read_text()
                    if fingerprint(text) != digests[row["msa_path"]]:
                        raise ValueError(f"MSA input changed: {row['msa_path']}")
                    alignment = crop_msa(
                        text,
                        row["bait_sequence"],
                        row["candidate_sequence"],
                        row["interval"],
                        row["construct_sequence"],
                        row["job_name"],
                    )
                    atomic_text(inputs / f"{row['job_name']}.a3m", alignment)
                try:
                    if any(inputs.glob("*.a3m")):
                        command = [
                            config["colabfold"]["binary"],
                            str(inputs),
                            str(output),
                            "--model-type",
                            "alphafold2_multimer_v3",
                            "--num-models",
                            "1",
                            "--model-order",
                            "1",
                            "--num-recycle",
                            str(config["colabfold"].get("num_recycle", 5)),
                            "--random-seed",
                            str(seed),
                            "--num-seeds",
                            "1",
                            "--msa-mode",
                            "mmseqs2_uniref_env",
                            "--pair-mode",
                            "unpaired_paired",
                            "--pair-strategy",
                            "greedy",
                            "--rank",
                            "multimer",
                            "--calc-extra-ptm",
                            "--sort-queries-by",
                            "msa_depth",
                            "--skip-output",
                            "msa,plots,pae_json",
                        ]
                        if dropout:
                            command.append("--use-dropout")
                        LOG.info(
                            "RUN AF-M %s: %d constructs; log %s",
                            setting,
                            len(batch),
                            output / "colabfold.log",
                        )
                        with (output / "colabfold.log").open("w") as log:
                            subprocess.run(
                                command,
                                check=True,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                env={
                                    **os.environ,
                                    "JAX_PLATFORMS": "cuda",
                                    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                                    "OMP_NUM_THREADS": str(
                                        config["runtime"].get("threads", 8)
                                    ),
                                    "MPLBACKEND": "Agg",
                                },
                            )
                finally:
                    missing = collect_batch(
                        config, data, batch, setting, output, archive, msa_paths
                    )
                if missing:
                    raise RuntimeError(
                        f"Incomplete AF-M predictions: {missing}; valid predictions were saved"
                    )


def collect_batch(config, data, jobs, setting, output, archive, msa_paths):
    """Validate batch predictions, archive raw files and save Models and ModelMetrics."""
    completed, files, missing = [], [], []
    for row in jobs:
        structures = list(output.glob(f"{row['job_name']}_unrelaxed_rank_001*.pdb"))
        scores = list(output.glob(f"{row['job_name']}_scores_rank_001*.json"))
        if len(structures) != 1 or len(scores) != 1:
            LOG.error("FAIL missing or ambiguous prediction files: %s", row["job_name"])
            missing.append(row["job_name"])
            continue
        structure, score = structures[0], scores[0]
        try:
            validate_chains(structure, row["bait_sequence"], row["construct_sequence"])
            values = confidence_metrics(
                read_json(score),
                len(row["bait_sequence"]),
                len(row["construct_sequence"]),
            )
            if not all(math.isfinite(values[k]) for k in ("actifptm", "iptm", "ptm")):
                raise ValueError("Nonfinite AF-M scores")
        except (ValueError, KeyError, OSError) as error:
            LOG.error("FAIL invalid prediction %s: %s", row["job_name"], error)
            missing.append(row["job_name"])
            continue
        completed.append((row, structure, score, values))
        files.extend([structure, score])
    files.extend(output.glob("*.log"))
    if files:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive.with_suffix(".tmp"), "w:gz") as saved:
            for path in dict.fromkeys(files):
                saved.add(path, arcname=path.name)
        archive.with_suffix(".tmp").replace(archive)
    if completed:
        work = config["work_dir"]
        models, metrics = data["models"], load_metrics(work)
        seed, dropout = INITIAL_SETTINGS[setting]
        for row, structure, score, values in completed:
            for pid, cid in row["aliases"]:
                mid = model_identity(pid, cid, setting)
                if mid in models:
                    continue
                pair = data["pairs"][pid]
                accession = data["modules"][pair.module_id].parent_protein
                models[mid] = Model(
                    mid,
                    pid,
                    cid,
                    "afm",
                    seed,
                    None,
                    dropout,
                    Path(structure.name),
                    Path(score.name),
                    msa_paths[(accession, pair.bait_id)],
                    run_id=archive.stem,
                    run_config_path=config["config_path"],
                    setting_label=setting,
                    archive_path=archive,
                )
                pair.model_ids.append(mid)
                metrics[mid] = ModelMetrics(
                    mid,
                    values["actifptm"],
                    values["iptm"],
                    values["ptm"],
                    interchain_pae=values["mean_interchain_pae"],
                    avg_idr_plddt=values["module_plddt"],
                )
        save_records(work, data)
        save_metrics(work, metrics)
    return missing


def run_initial(config, data, models):
    """Run the missing initial AF-M settings for each eligible module–bait pair."""
    if all(
        model_identity(pair.pair_id, pair.base_construct_id, setting) in models
        for pair in data["pairs"].values()
        if not (config.get("filter_topology") and pair.topology_eligible is False)
        for setting in INITIAL_SETTINGS
    ):
        return
    from .process_msas import prepare_msas

    run_models(config, data, models, prepare_msas(config, data))
