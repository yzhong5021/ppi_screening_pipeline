"""Score AF-M/AF3 confidence (actifpTM, ipSAE, pdockQ2,  etc.) and interfaces and create ModelMetrics records.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from scipy.spatial.distance import cdist

from .records import (
    ModelMetrics,
    read_json,
    read_tsv,
    residue_list,
    safe_float,
    write_tsv,
)

LOG = logging.getLogger(__name__)

INITIAL_SETTINGS = {"s1_nodrop": (1, False), "s2_drop": (2, True), "s3_drop": (3, True)}


def read_confidence(path, method="afm"):
    """Read the model confidence JSON and the separate AF3 summary when present."""
    payload = json.loads(path.read_text())
    if method == "af3" and not {"iptm", "ptm"} <= payload.keys():
        summary = summary_path(path)
        if summary == path or not summary.is_file():
            raise FileNotFoundError(f"Missing AF3 summary confidence: {summary}")
        payload.update(json.loads(summary.read_text()))
    return payload


def iter_model_files(models):
    """Extract the requested structure/confidence files from each archive for analysis."""
    archives = defaultdict(list)
    for model in models:
        if model.confidence_path is None:
            raise FileNotFoundError(f"Missing confidence reference: {model.model_id}")
        if model.archive_path is None:
            if (
                not model.structure_path.is_file()
                or not model.confidence_path.is_file()
            ):
                raise FileNotFoundError(f"Incomplete prediction: {model.model_id}")
            yield model, model.structure_path, model.confidence_path
        else:
            archives[model.archive_path].append(model)
    for archive, items in archives.items():
        pairs = defaultdict(list)
        for model in items:
            pairs[(str(model.structure_path), str(model.confidence_path))].append(model)
        wanted = {member for pair in pairs for member in pair}
        with tempfile.TemporaryDirectory(
            dir=os.environ.get("SLURM_TMPDIR")
        ) as temporary:
            found = {}
            with tarfile.open(archive, "r|gz") as tar:
                for index, member in enumerate(tar):
                    if member.name not in wanted:
                        continue
                    if not member.isfile() or not member.size:
                        raise ValueError(
                            f"Invalid archived model output: {member.name}"
                        )
                    path = Path(temporary) / str(index)
                    path = path.with_suffix(Path(member.name).suffix)
                    with tar.extractfile(member) as stream:
                        path.write_bytes(stream.read())
                    found[member.name] = path
                    for pair in list(pairs):
                        if not all(name in found for name in pair):
                            continue
                        for model in pairs.pop(pair):
                            yield model, *(found[name] for name in pair)

                    needed = {name for pair in pairs for name in pair}
                    for name in list(found):
                        if name not in needed:
                            found.pop(name).unlink()
                    if not pairs:
                        break
            if pairs:
                raise FileNotFoundError(
                    f"Missing archive members in {archive}: {list(pairs)[:3]}"
                )


@contextlib.contextmanager
def model_files(model):
    """Open one Model structure/confidence pair from its files or archive."""
    files = iter_model_files([model])
    try:
        _, structure, confidence = next(files)
        yield structure, confidence
    finally:
        files.close()


def confidence_metrics(payload: dict, bait_length: int, construct_length: int) -> dict:
    """Average both interchain PAE blocks and the candidate-chain pLDDT values."""
    pae = np.asarray(payload.get("pae", []), dtype=float)
    plddt = np.asarray(payload.get("plddt", []), dtype=float)
    length = bait_length + construct_length
    if pae.shape != (length, length) or not np.isfinite(pae).all():
        raise ValueError(
            f"Invalid confidence PAE shape/values: {pae.shape}, expected {(length, length)}"
        )
    if plddt.size and (plddt.shape != (length,) or not np.isfinite(plddt).all()):
        raise ValueError("Invalid confidence pLDDT shape/values")
    value = score_from_pairwise(payload.get("pairwise_actifptm"))
    if not math.isfinite(value):
        value = safe_float(payload.get("actifptm"))
    interchain = float(
        np.nanmean(
            [
                np.nanmean(pae[:bait_length, bait_length:]),
                np.nanmean(pae[bait_length:, :bait_length]),
            ]
        )
    )
    return dict(
        actifptm=value,
        iptm=safe_float(payload.get("iptm")),
        ptm=safe_float(payload.get("ptm")),
        mean_interchain_pae=interchain,
        module_plddt=float(np.nanmean(plddt[bait_length:])) if plddt.size else math.nan,
    )


def classify_rows(rows: list[dict], threshold: float = 0.3) -> tuple[bool | None, str]:
    if len(rows) != 3 or {row["setting_label"] for row in rows} != set(
        INITIAL_SETTINGS
    ):
        return None, "incomplete_initial_settings"
    for row in rows:
        seed, dropout = INITIAL_SETTINGS[row["setting_label"]]
        if (
            int(row["seed"]) != seed
            or str(row["dropout"]).lower() != str(dropout).lower()
        ):
            raise ValueError(
                f"Initial setting identity disagrees with seed/dropout: {row['setting_label']}"
            )
    if not all(
        math.isfinite(safe_float(row.get(key)))
        for row in rows
        for key in ("actifptm", "iptm", "ptm")
    ):
        return None, "nonfinite_initial_scores"
    values = [float(row["actifptm"]) for row in rows]
    return max(values) >= threshold, ""


def load_metrics(work):
    """Read model_metrics.tsv into ModelMetrics objects; blank values stay unavailable."""
    path = work / "model_metrics.tsv"
    records = []
    for row in read_tsv(path) if path.is_file() else []:
        values = {}
        for key in ModelMetrics.__dataclass_fields__:
            value = row.get(key)
            if key == "model_id":
                values[key] = value
            elif key.endswith("_interface_residues"):
                values[key] = tuple(json.loads(value)) if value else None
            else:
                values[key] = safe_float(value) if value not in (None, "") else None
        records.append(ModelMetrics(**values))
    from .records import unique

    return unique(records, "model_id")


def save_metrics(work, metrics):
    write_tsv(
        work / "model_metrics.tsv",
        [
            {
                key: (
                    json.dumps(value, separators=(",", ":"))
                    if isinstance(value, tuple)
                    else ""
                    if value is None
                    or isinstance(value, float)
                    and not math.isfinite(value)
                    else value
                )
                for key, value in dataclasses.asdict(metrics[mid]).items()
            }
            for mid in sorted(metrics)
        ],
        list(ModelMetrics.__dataclass_fields__),
    )


def initial_models(pair, models):
    return [
        models[mid]
        for mid in pair.model_ids
        if models[mid].method == "afm"
        and models[mid].construct_id == pair.base_construct_id
    ]


def classify_pairs(data, models, metrics, config):
    for pair in data["pairs"].values():
        previous_status = pair.status
        if pair.topology_eligible is False and config.get("filter_topology", False):
            pair.actifptm_pass = None
            pair.status, pair.filter_reason = "excluded", "topology_incompatible"
            if previous_status != pair.status:
                LOG.info("EXCLUDE %s: %s", pair.pair_id, pair.filter_reason)
            continue
        rows = [
            dict(
                setting_label=model.setting_label,
                seed=model.seed,
                dropout=model.dropout,
                actifptm=metrics[model.model_id].actifptm,
                iptm=metrics[model.model_id].iptm,
                ptm=metrics[model.model_id].ptm,
            )
            for model in initial_models(pair, models)
            if model.model_id in metrics
        ]
        pair.actifptm_pass, reason = classify_rows(
            rows,
            float(config.get("actifptm_threshold", 0.3)),
        )
        pair.status = (
            "incomplete"
            if pair.actifptm_pass is None
            else "pass"
            if pair.actifptm_pass
            else "screened_out"
        )
        pair.filter_reason = (
            reason
            if pair.actifptm_pass is None
            else ""
            if pair.actifptm_pass
            else "actifptm_below_threshold"
        )
        if previous_status != pair.status and pair.status == "screened_out":
            LOG.info("EXCLUDE %s: %s", pair.pair_id, pair.filter_reason)


def reference_model(pair, models, metrics):
    """Choose the initial AF-M Model with highest actifpTM; break ties by confidence path."""
    candidates = initial_models(pair, models)
    if not candidates or any(
        not math.isfinite(safe_float(metrics[m.model_id].actifptm)) for m in candidates
    ):
        raise ValueError(
            f"Cannot select reference from absent/nonfinite scores: {pair.pair_id}"
        )
    return min(
        candidates,
        key=lambda m: (-metrics[m.model_id].actifptm, str(m.confidence_path)),
    )


def collect_model_metrics(work, data, models):
    """Read missing model confidences and write their ModelMetrics to model_metrics.tsv."""
    metrics = load_metrics(work)
    unknown = set(metrics) - set(models)
    if unknown:
        raise ValueError(f"Metrics refer to unknown models: {sorted(unknown)[:3]}")
    archives = defaultdict(lambda: defaultdict(list))

    def add(model, payload):
        pair = data["pairs"][model.pair_id]
        construct = data["constructs"][model.construct_id]
        values = confidence_metrics(
            payload, len(data["baits"][pair.bait_id].sequence), len(construct.sequence)
        )
        metrics[model.model_id] = ModelMetrics(
            model.model_id,
            values["actifptm"],
            values["iptm"],
            values["ptm"],
            interchain_pae=values["mean_interchain_pae"],
            avg_idr_plddt=values["module_plddt"],
        )

    for model in models.values():
        if model.model_id in metrics:
            if model.method == "af3" or all(
                math.isfinite(safe_float(getattr(metrics[model.model_id], key)))
                for key in ("actifptm", "iptm", "ptm")
            ):
                continue
        if model.archive_path:
            archives[model.archive_path][str(model.confidence_path)].append(model)
        else:
            add(model, read_confidence(model.confidence_path, model.method))
    for archive, wanted in archives.items():
        logging.getLogger(__name__).info("RUN confidence validation %s", archive)
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.name in wanted:
                    payload = json.load(tar.extractfile(member))
                    for model in wanted.pop(member.name):
                        add(model, payload)
        if wanted:
            raise FileNotFoundError(
                f"Missing confidence members in {archive}: {list(wanted)[:3]}"
            )
    save_metrics(work, metrics)
    return metrics


def validate_model_artifacts(models, work=None, data=None):
    """Validate new predictions and reject changed retained artifacts before reuse."""
    from .records import fingerprint, write_json

    if data is None and work and (work / "records.json").is_file():
        from .records import load_records

        data = load_records(work)
    marker = work / "models.complete.json" if work else None
    previous = read_json(marker) if marker and marker.is_file() else {}
    current = {}
    archives = defaultdict(list)
    pending = []
    for model in models.values():
        if model.confidence_path is None:
            raise FileNotFoundError(f"Missing model confidence: {model.model_id}")
        if model.archive_path:
            archives[model.archive_path].append(model)
            continue
        paths = [model.structure_path, model.confidence_path]
        if model.method == "af3":
            summary = summary_path(model.confidence_path)
            if summary.is_file() or str(summary) in previous:
                paths.append(summary)
        changed = False
        for path in paths:
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(
                    f"Missing model artifact: {model.model_id}: {path}"
                )
            stat = path.stat()
            key = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            old = previous.get(str(path))
            if old is not None and old != key:
                raise ValueError(
                    f"Retained model artifact changed: {path}; restore the validated output"
                )
            changed |= old != key
            current[str(path)] = key
        if changed:
            pending.append(model)
    for archive, items in archives.items():
        if not archive.is_file() or not archive.stat().st_size:
            raise FileNotFoundError(f"Missing prediction archive: {archive}")
        wanted = {
            str(path)
            for model in items
            for path in (model.structure_path, model.confidence_path)
        }
        stat = archive.stat()
        key = dict(
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            members=fingerprint(sorted(wanted)),
        )
        old = previous.get(str(archive))
        if old is not None and any(
            old[name] != key[name] for name in ("size", "mtime_ns")
        ):
            raise ValueError(
                f"Retained prediction archive changed: {archive}; restore the validated output"
            )
        if old != key:
            found = set()
            with tarfile.open(archive, "r|gz") as tar:
                for member in tar:
                    if member.name in wanted and member.isfile() and member.size:
                        found.add(member.name)
            if found != wanted:
                raise FileNotFoundError(
                    f"Missing archive members in {archive}: {sorted(wanted - found)[:3]}"
                )
            pending.extend(items)
        current[str(archive)] = key
    for model, structure, confidence in iter_model_files(pending):
        parsed = parse_structure(structure)
        len_a, len_b = (len(residues_for_chain(parsed, chain)) for chain in ("A", "B"))
        if not len_a or not len_b:
            raise ValueError(f"Missing model chain: {model.model_id}")
        if data is not None:
            pair = data["pairs"][model.pair_id]
            validate_chains(
                structure,
                data["baits"][pair.bait_id].sequence,
                data["constructs"][model.construct_id].sequence,
            )
        values = confidence_metrics(
            read_confidence(confidence, model.method), len_a, len_b
        )
        if model.method == "afm" and not all(
            math.isfinite(values[name]) for name in ("actifptm", "iptm", "ptm")
        ):
            raise ValueError(f"Nonfinite model confidence: {model.model_id}")
    if marker and current != previous:
        write_json(marker, current)


def summary_path(path):
    """Return the native AF3 summary filename corresponding to its confidence file."""
    if "_full_data_" in path.name:
        return path.with_name(path.name.replace("_full_data_", "_summary_confidences_"))
    return path.with_name(
        path.name.replace("confidences.json", "summary_confidences.json")
    )


def score_from_pairwise(value: Any) -> float:
    if isinstance(value, dict):
        for key in ("A-B", "B-A", "0-1", "1-0"):
            if key in value:
                return safe_float(value[key])
    if isinstance(value, list):
        arr = np.array(value, dtype=float)
        if arr.ndim == 2 and arr.shape[0] > 1 and arr.shape[1] > 1:
            return float(np.nanmean([arr[0, 1], arr[1, 0]]))
    return safe_float(value)


def analyze_structure(path, payload, cutoff=5.0):
    """Find interchain heavy-atom contacts and calculate ipSAE and pdockQ2 for this structure."""
    from . import ipsae, pdockq

    structure = parse_structure(path)
    pae = np.asarray(payload["pae"], dtype=float)
    a, b, pairs = heavy_atom_contacts(path, "A", "B", cutoff, pae, structure)
    scores = pdockq.chain_pdockq2_scores(structure, cutoff=10.0, chain_ids=("A", "B"))
    return dict(
        n_ctd_interface_residues=len(a),
        n_candidate_interface_residues=len(b),
        ctd_residues=",".join(map(str, sorted(a))),
        candidate_residues=",".join(map(str, sorted(b))),
        mean_chain_pdockq2=float(np.mean(list(scores.values())))
        if scores
        else math.nan,
        ipsae=ipsae.pair_ipsae(structure, pae, pae_cutoff=10.0),
    ), pairs


def parse_structure(path: Path):
    if path.suffix.lower() == ".cif":
        return MMCIFParser(QUIET=True).get_structure(path.stem, path)
    return PDBParser(QUIET=True).get_structure(path.stem, path)


def residues_for_chain(structure, chain_id: str):
    model = structure[0]
    if chain_id not in model:
        return []
    return [res for res in model[chain_id] if res.id[0] == " "]


def pae_for_contact(
    pae: np.ndarray | None, len_a: int, res_idx_a: int, res_idx_b: int
) -> tuple[float, float, float]:
    if pae is None:
        return float("nan"), float("nan"), float("nan")
    idx_a = res_idx_a - 1
    idx_b = len_a + res_idx_b - 1
    if idx_a < 0 or idx_b < 0 or idx_a >= pae.shape[0] or idx_b >= pae.shape[1]:
        return float("nan"), float("nan"), float("nan")
    pae_ab = float(pae[idx_a, idx_b])
    pae_ba = (
        float(pae[idx_b, idx_a])
        if idx_b < pae.shape[0] and idx_a < pae.shape[1]
        else float("nan")
    )
    finite = [value for value in [pae_ab, pae_ba] if math.isfinite(value)]
    mean_pae = float(np.mean(finite)) if finite else float("nan")
    return mean_pae, pae_ab, pae_ba


def heavy_atom_contacts(
    model_path: Path,
    chain_a: str,
    chain_b: str,
    cutoff: float = 5.0,
    pae: np.ndarray | None = None,
    structure=None,
) -> tuple[set[int], set[int], list[dict[str, Any]]]:
    if structure is None:
        structure = parse_structure(model_path)
    res_a = residues_for_chain(structure, chain_a)
    res_b = residues_for_chain(structure, chain_b)
    if not res_a or not res_b:
        return set(), set(), []

    atoms_a = [
        (idx, atom)
        for idx, res in enumerate(res_a, start=1)
        for atom in res.get_atoms()
        if atom.element != "H"
    ]
    atoms_b = [
        (idx, atom)
        for idx, res in enumerate(res_b, start=1)
        for atom in res.get_atoms()
        if atom.element != "H"
    ]
    if not atoms_a or not atoms_b:
        return set(), set(), []
    coords_a = np.array([atom.coord for _, atom in atoms_a])
    coords_b = np.array([atom.coord for _, atom in atoms_b])
    dists = cdist(coords_a, coords_b)
    hit_a, hit_b = np.where(dists <= cutoff)
    contacts_a: set[int] = set()
    contacts_b: set[int] = set()
    pairs: dict[tuple[int, int], float] = {}
    for atom_a_idx, atom_b_idx in zip(hit_a, hit_b):
        res_idx_a = atoms_a[atom_a_idx][0]
        res_idx_b = atoms_b[atom_b_idx][0]
        contacts_a.add(res_idx_a)
        contacts_b.add(res_idx_b)
        key = (res_idx_a, res_idx_b)
        pairs[key] = min(
            pairs.get(key, float("inf")), float(dists[atom_a_idx, atom_b_idx])
        )
    pair_rows = []
    for (a, b), dist in sorted(pairs.items()):
        mean_pae, pae_ab, pae_ba = pae_for_contact(pae, len(res_a), a, b)
        pair_rows.append(
            {
                "ctd_residue": a,
                "candidate_residue": b,
                "min_distance": dist,
                "pae": mean_pae,
                "pae_ab": pae_ab,
                "pae_ba": pae_ba,
            }
        )
    return contacts_a, contacts_b, pair_rows


def interface_result(value, row):
    """Return ModelMetrics with this Model's interface residue lists, ipSAE and pdockQ2."""
    from dataclasses import replace

    return replace(
        value,
        ipsae=row["ipsae"],
        pdockq2=row["mean_chain_pdockq2"],
        bait_interface_residues=tuple(sorted(residue_list(row["ctd_residues"]))),
        candidate_interface_residues=tuple(
            sorted(residue_list(row["candidate_residues"]))
        ),
    )


def analyze_models(config, data, models, metrics):
    """Calculate missing interfaces and update ModelMetrics and mean contact PAE."""
    from .records import load_table, write_tsv

    work = config["work_dir"]
    eligible = [
        model
        for model in models.values()
        if data["pairs"][model.pair_id].actifptm_pass is True
    ]
    refresh = {
        model.pair_id
        for model in eligible
        if model.method == "afm"
        and model.construct_id == data["pairs"][model.pair_id].base_construct_id
        and metrics[model.model_id].candidate_interface_residues is None
    }
    selected = [
        model
        for model in eligible
        if (
            model.method == "afm"
            and model.construct_id == data["pairs"][model.pair_id].base_construct_id
            and model.pair_id in refresh
        )
        or metrics[model.model_id].candidate_interface_residues is None
    ]
    if not selected:
        return
    contacts = {pid: [] for pid in refresh}
    for model, structure, confidence in iter_model_files(selected):
        LOG.info("RUN interface %s", model.model_id)
        pair = data["pairs"][model.pair_id]
        validate_chains(
            structure,
            data["baits"][pair.bait_id].sequence,
            data["constructs"][model.construct_id].sequence,
        )
        row, pairs = analyze_structure(
            structure, read_json(confidence), float(config.get("interface_cutoff", 5))
        )
        metrics[model.model_id] = interface_result(metrics[model.model_id], row)
        if model.method == "afm" and model.construct_id == pair.base_construct_id:
            contacts[model.pair_id].extend(item["pae"] for item in pairs)
    pae = {row["pair_id"]: row for row in load_table(work, "contact_pae.tsv")}
    for pid, values in contacts.items():
        pae[pid] = dict(
            pair_id=pid,
            mean_interface_PAE=sum(values) / len(values) if values else math.nan,
        )
    write_tsv(work / "contact_pae.tsv", pae.values())
    save_metrics(work, metrics)


def clear_results(work):
    """Clear interface results after the contact cutoff changes; keep confidence scores."""
    from dataclasses import replace

    metrics = load_metrics(work)
    save_metrics(
        work,
        {
            mid: replace(
                value,
                ipsae=None,
                pdockq2=None,
                bait_interface_residues=None,
                candidate_interface_residues=None,
            )
            for mid, value in metrics.items()
        },
    )


def validate_chains(path, bait_sequence, candidate_sequence):
    from .process_inputs import AA_TO_LETTER

    structure = parse_structure(path)[0]
    for chain_id, expected in [("A", bait_sequence), ("B", candidate_sequence)]:
        if chain_id not in structure:
            raise ValueError(f"Missing chain {chain_id}: {path}")
        observed = "".join(
            AA_TO_LETTER.get(residue.resname.upper(), "X")
            for residue in structure[chain_id]
            if residue.id[0] == " "
        )
        if observed != expected:
            raise ValueError(f"Canonical chain sequence mismatch: {path}/{chain_id}")
