"""Extend passing IDRs by up to 50 residues on each side and run ColabFold."""

from __future__ import annotations

from .process_msas import crop_msa
from .records import Construct


def extended_interval(base, length, domains):
    start = max(1, base[0] - 50)
    end = min(length, base[1] + 50)
    for domain in domains:
        if domain[1] < base[0]:
            start = max(start, domain[1] + 1)
        if domain[0] > base[1]:
            end = min(end, domain[0] - 1)
    return start, end


def prepare_extensions(data, msa_paths, metrics):
    """Create bounded Constructs and link exactly identical inputs within a bait."""

    groups = {}
    for pair in data["pairs"].values():
        module = data["modules"][pair.module_id]
        if pair.actifptm_pass is not True or module.structure_type != "idr":
            continue
        candidate = data["candidates"][module.parent_protein]
        domains = [
            m.final_interval
            for m in data["modules"].values()
            if m.parent_protein == candidate.uniprot_id and m.structure_type == "domain"
        ]
        bounds = extended_interval(module.final_interval, candidate.length, domains)
        construct_id = f"{module.module_id}_ext50"
        construct = data["constructs"].get(construct_id)
        if construct is None:
            construct = Construct(
                construct_id,
                module.module_id,
                bounds,
                candidate.sequence[bounds[0] - 1 : bounds[1]],
                module.final_interval[0] - bounds[0],
                bounds[1] - module.final_interval[1],
            )
        elif not (
            bounds[0] <= construct.interval[0] <= module.final_interval[0]
            and module.final_interval[1] <= construct.interval[1] <= bounds[1]
        ):
            raise ValueError(f"Saved context outside allowed bounds: {construct_id}")
        data["constructs"][construct_id] = construct
        if construct_id not in pair.construct_ids:
            pair.construct_ids.append(construct_id)
        bait = data["baits"][pair.bait_id]
        alignment = crop_msa(
            msa_paths[(candidate.uniprot_id, pair.bait_id)].read_text(),
            bait.sequence,
            candidate.sequence,
            construct.interval,
            construct.sequence,
            construct_id,
        )
        lines = alignment.splitlines()
        lines[1] = ">query"
        key = (pair.bait_id, bait.sequence, construct.sequence, "\n".join(lines))
        groups.setdefault(key, []).append((pair.pair_id, construct_id))
    links = {}
    for aliases in groups.values():
        representative = next(
            (
                alias
                for alias in aliases
                if context_complete(data["pairs"][alias[0]], data["models"], metrics)
            ),
            aliases[0],
        )
        links.update((alias, representative) for alias in aliases)
    return links


def reuse_aliases(work, data, models, links, msa_paths):
    """Add Model and metric links for Constructs sharing an identical completed prediction."""
    from dataclasses import replace

    from .records import save_records
    from .run_afm import model_identity
    from .score_models import load_metrics, save_metrics

    metrics = load_metrics(work)
    for (pair_id, cid), (rep_pair, rep_cid) in links.items():
        mid = model_identity(pair_id, cid, "s1_nodrop")
        representative = model_identity(rep_pair, rep_cid, "s1_nodrop")
        if mid in models or representative not in models:
            continue
        models[mid] = replace(
            models[representative],
            model_id=mid,
            pair_id=pair_id,
            construct_id=cid,
            msa_path=msa_paths[
                (
                    data["modules"][data["pairs"][pair_id].module_id].parent_protein,
                    data["pairs"][pair_id].bait_id,
                )
            ],
        )
        data["pairs"][pair_id].model_ids.append(mid)
        if representative in metrics:
            metrics[mid] = replace(metrics[representative], model_id=mid)
    data["models"] = models
    save_records(work, data)
    save_metrics(work, metrics)


def run_pending(config, data, models):
    """Run missing s1_nodrop context predictions and retain completed older settings."""
    from . import process_msas, run_afm
    from .score_models import load_metrics

    metrics = load_metrics(config["work_dir"])
    if not any(
        pair.actifptm_pass is True
        and data["modules"][pair.module_id].structure_type == "idr"
        and not context_complete(pair, models, metrics)
        for pair in data["pairs"].values()
    ):
        return
    paths = process_msas.prepare_msas(config, data)
    links = prepare_extensions(data, paths, metrics)
    reuse_aliases(config["work_dir"], data, models, links, paths)
    run_afm.run_models(config, data, models, paths, "context", links)


def context_complete(pair, models, metrics):
    """Require the non-dropout seed-1 context with finite confidence scores."""
    import math

    return any(
        model.method == "afm"
        and model.construct_id != pair.base_construct_id
        and model.setting_label == "s1_nodrop"
        and model.seed == 1
        and model.dropout is False
        and model.model_id in metrics
        and all(
            value is not None and math.isfinite(value)
            for value in (
                metrics[model.model_id].actifptm,
                metrics[model.model_id].iptm,
                metrics[model.model_id].ptm,
            )
        )
        for model in (models[mid] for mid in pair.model_ids)
    )
