"""Define Bait, Candidate, Module, Construct, Pair, Model and ModelMetrics objects;

Standardize 1-based, inclusive coordinates for protein sequences, and i/o for TSV, JSON and
YAML files. Objects refer to each other by ID and to structures/MSAs by path.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

StructureType = Literal["domain", "idr"]


def interval(value) -> tuple[int, int]:
    if len(value) != 2 or any(isinstance(v, bool) or int(v) != v for v in value):
        raise ValueError(f"Expected two integer closed coordinates: {value!r}")
    start, end = map(int, value)
    if not 1 <= start <= end:
        raise ValueError(f"Invalid 1-based closed interval: {start}-{end}")
    return start, end


def sequence_slice(sequence: str, bounds) -> str:
    start, end = interval(bounds)
    if end > len(sequence):
        raise ValueError(
            f"Interval {start}-{end} exceeds sequence length {len(sequence)}"
        )
    return sequence[start - 1 : end]


def validate_sequence(sequence: str) -> None:
    if not sequence or re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYUBZOXJ]+", sequence) is None:
        raise ValueError(
            "Protein sequence must be nonempty uppercase amino-acid letters"
        )


@dataclass(frozen=True)
class Region:
    """A 1-based inclusive interval used when combining annotations."""

    start: int
    end: int

    def __post_init__(self):
        interval((self.start, self.end))

    @property
    def length(self):
        return self.end - self.start + 1

    def to_slice(self):
        return slice(self.start - 1, self.end)

    def overlaps(self, other):
        return self.start <= other.end and other.start <= self.end

    def touches(self, other, gap=0):
        return self.start <= other.end + gap + 1 and other.start <= self.end + gap + 1

    def union(self, other):
        return Region(min(self.start, other.start), max(self.end, other.end))


@dataclass(frozen=True)
class Bait:
    """The fixed protein sequence paired with candidate modules."""

    bait_id: str
    uniprot_id: str
    interval: tuple[int, int]
    sequence: str
    structure_type: StructureType
    bait_topology: Literal["intracellular", "extracellular", "unknown"] = "unknown"

    def __post_init__(self):
        object.__setattr__(self, "interval", interval(self.interval))
        validate_sequence(self.sequence)
        if len(self.sequence) != self.interval[1] - self.interval[0] + 1:
            raise ValueError(f"Bait length/interval mismatch: {self.bait_id}")
        if not self.bait_id or self.structure_type not in {"domain", "idr"}:
            raise ValueError(f"Invalid bait identity/type: {self.bait_id}")
        if self.bait_topology not in {"intracellular", "extracellular", "unknown"}:
            raise ValueError(f"Invalid bait topology: {self.bait_id}")


@dataclass
class Candidate:
    """A full-length candidate protein with its canonical sequence and annotations."""

    uniprot_id: str
    gene_name: str | None
    sequence: str
    metadata: dict = field(default_factory=dict)
    structure_path: Path | None = None
    topology: list[dict] = field(default_factory=list)
    module_ids: list[str] = field(default_factory=list)

    def __post_init__(self):
        validate_sequence(self.sequence)

    @property
    def length(self):
        return len(self.sequence)


@dataclass
class Module:
    """A candidate domain or IDR, located in canonical parent coordinates."""

    module_id: str
    parent_protein: str
    structure_type: StructureType
    raw_interval: tuple[int, int]
    final_interval: tuple[int, int]
    sources: list[str] = field(default_factory=list)
    interpro_annotation: str = ""
    slim_id: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.raw_interval = interval(self.raw_interval)
        self.final_interval = interval(self.final_interval)
        if self.structure_type not in {"domain", "idr"}:
            raise ValueError(f"Invalid module type: {self.module_id}")
        if not (
            self.final_interval[0]
            <= self.raw_interval[0]
            <= self.raw_interval[1]
            <= self.final_interval[1]
        ):
            raise ValueError(f"Raw interval outside modeled module: {self.module_id}")


@dataclass(frozen=True)
class Construct:
    """The exact candidate interval and sequence submitted for modeling."""

    construct_id: str
    module_id: str
    interval: tuple[int, int]
    sequence: str
    extension_left: int = 0
    extension_right: int = 0

    def __post_init__(self):
        object.__setattr__(self, "interval", interval(self.interval))
        validate_sequence(self.sequence)
        if len(self.sequence) != self.interval[1] - self.interval[0] + 1:
            raise ValueError(f"Construct length mismatch: {self.construct_id}")
        if min(self.extension_left, self.extension_right) < 0:
            raise ValueError(f"Negative extension: {self.construct_id}")


@dataclass
class Pair:
    """One bait–module pairing, including its base and extended predictions."""

    pair_id: str
    bait_id: str
    module_id: str
    construct_ids: list[str]
    model_ids: list[str] = field(default_factory=list)
    topology_eligible: bool | None = None
    actifptm_pass: bool | None = None
    status: str = "not_run"
    filter_reason: str = ""
    reference_label: str | None = None
    reference_scope: str | None = None

    @property
    def base_construct_id(self):
        if not self.construct_ids:
            raise ValueError(f"Pair has no base construct: {self.pair_id}")
        return self.construct_ids[0]


@dataclass(frozen=True)
class Model:
    """One AF-M or AF3 prediction for a Pair, Construct, seed and sample."""

    model_id: str
    pair_id: str
    construct_id: str
    method: Literal["afm", "af3"]
    seed: int | None
    sample_index: int | None
    dropout: bool | None
    structure_path: Path
    confidence_path: Path | None
    msa_path: Path | None = None
    bait_msa_path: Path | None = None
    run_id: str = ""
    run_config_path: Path | None = None
    setting_label: str = ""
    archive_path: Path | None = None

    def __post_init__(self):
        if self.method not in {"afm", "af3"}:
            raise ValueError(f"Unknown model method: {self.method}")
        if self.dropout is not None and not isinstance(self.dropout, bool):
            raise ValueError(f"Model dropout must be boolean or null: {self.model_id}")
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in (self.seed, self.sample_index)
        ):
            raise ValueError(
                f"Model seed/sample must be nonnegative integers or null: {self.model_id}"
            )


@dataclass(frozen=True)
class ModelMetrics:
    """Confidence scores and interface results for one Model."""

    model_id: str
    actifptm: float | None = None
    iptm: float | None = None
    ptm: float | None = None
    ipsae: float | None = None
    pdockq2: float | None = None
    interchain_pae: float | None = None
    avg_idr_plddt: float | None = None
    bait_interface_residues: tuple[int, ...] | None = None
    candidate_interface_residues: tuple[int, ...] | None = None

    def __post_init__(self):
        if (self.bait_interface_residues is None) != (
            self.candidate_interface_residues is None
        ):
            raise ValueError(f"Incomplete interface residue result: {self.model_id}")
        for positions in (
            self.bait_interface_residues,
            self.candidate_interface_residues,
        ):
            if positions is not None and (
                len(positions) != len(set(positions))
                or any(
                    not isinstance(pos, int) or isinstance(pos, bool) or pos < 1
                    for pos in positions
                )
            ):
                raise ValueError(
                    f"Invalid interface residue positions: {self.model_id}"
                )


def unique(records, key):
    output = {}
    for record in records:
        value = getattr(record, key)
        if value in output:
            raise ValueError(f"Duplicate {key}: {value}")
        output[value] = record
    return output


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def clean_name(value, fallback="item", max_len=80):
    value = re.sub(r"<[^>]+>", "", value or "").strip()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    return value[:max_len].strip("._-") or fallback


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value):
    def encode(obj):
        if isinstance(obj, Path):
            return str(obj)
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        raise TypeError(type(obj).__name__)

    atomic_text(
        path, json.dumps(value, default=encode, indent=2, allow_nan=False) + "\n"
    )


def write_tsv(path: Path, rows, fields=None):
    import io

    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        if not fields and path.is_file():
            with path.open(newline="") as handle:
                fields = next(csv.reader(handle, delimiter="\t"), [])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, delimiter="\t", fieldnames=fields, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def read_json(path: Path):
    return json.loads(path.read_text())


def load_config(path: Path) -> dict:
    path = path.expanduser().resolve()
    project = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    for key in (
        "candidates_tsv",
        "baits_json",
        "reference_pairs_tsv",
        "work_dir",
        "results_dir",
        "af3_results_dir",
    ):
        if config.get(key) is not None:
            value = Path(config[key]).expanduser()
            config[key] = (
                value.resolve() if value.is_absolute() else (project / value).resolve()
            )
    for section, name in (
        ("colabfold", "binary"),
        ("foldx", "binary"),
        ("tools", "chainsaw_script"),
    ):
        value = config.get(section, {}).get(name)
        if value and ("/" in str(value) or name == "chainsaw_script"):
            value = Path(value).expanduser()
            config[section][name] = str(
                value.absolute()
                if value.is_absolute()
                else (project / value).absolute()
            )
    config["config_path"] = path
    return config


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


def merge_regions(regions, gap=0):
    ordered = sorted(regions, key=lambda r: (r.start, r.end))
    merged = []
    for region in ordered:
        if merged and merged[-1].touches(region, gap=gap):
            merged[-1] = merged[-1].union(region)
        else:
            merged.append(region)
    return merged


def load_table(work, name):
    """Read an optional stage table; absent output is an empty result set."""
    path = work / name
    return read_tsv(path) if path.is_file() else []


def module_identity(accession: str, name: str) -> str:
    """Qualify display names with their parent accession for stable identity."""
    return f"{accession}__{name}"


def pair_identity(accession: str, name: str, bait_id: str) -> str:
    return f"{module_identity(accession, name)}_{bait_id}"


def save_records(work, data, identity=None):
    """Write Candidate, Bait, Module, Construct, Pair and Model records to records.json."""
    validate_records(data)
    if "models" in data:
        validate_models(data, data["models"])
    path = work / "records.json"
    if identity is None and path.is_file():
        identity = read_json(path).get("input_identity")
    payload = {
        kind: [dataclasses.asdict(record) for record in data.get(kind, {}).values()]
        for kind in ENTITY_TYPES
    }
    payload["input_identity"] = identity
    write_json(path, payload)


def load_records(work):
    """Load records.json, restore Path fields, and check sequence and object references."""
    payload = read_json(work / "records.json")
    output = {}
    for kind, cls in ENTITY_TYPES.items():
        rows = payload[kind]
        if kind == "models":
            for row in rows:
                for name in (
                    "structure_path",
                    "confidence_path",
                    "msa_path",
                    "bait_msa_path",
                    "run_config_path",
                    "archive_path",
                ):
                    if row.get(name) is not None:
                        row[name] = Path(row[name])
        if kind == "candidates":
            for row in rows:
                if row.get("structure_path"):
                    row["structure_path"] = Path(row["structure_path"])
        key = {
            "baits": "bait_id",
            "candidates": "uniprot_id",
            "modules": "module_id",
            "constructs": "construct_id",
            "pairs": "pair_id",
            "models": "model_id",
        }[kind]
        output[kind] = unique([cls(**row) for row in rows], key)
    validate_records(output)
    validate_models(output, output["models"])
    return output


def load_models(work):
    return load_records(work)["models"]


def annotation_metadata(metadata, known, identity):
    """Check duplicated input fields against record values and retain the other annotations."""
    result = dict(metadata)
    for key, expected in known.items():
        if key in result and str(result.pop(key) or "") != str(expected or ""):
            raise ValueError(f"Conflicting {key}: {identity}")
    return result


def module_columns(module, candidate):
    """Build the module table fields from its Module and parent Candidate."""
    start, end = module.final_interval
    return dict(
        accession=module.parent_protein,
        module_type=module.structure_type,
        start=start,
        end=end,
        length=end - start + 1,
        sequence=sequence_slice(candidate.sequence, module.final_interval),
        gene_name=candidate.gene_name,
        protein_name=candidate.metadata.get("protein_name", ""),
        group=candidate.metadata.get("group", "test"),
        source_methods=",".join(module.sources)
        if module.structure_type == "domain"
        else "",
        source_names=module.interpro_annotation,
        motif_start=module.raw_interval[0] if module.slim_id else "",
        motif_end=module.raw_interval[1] if module.slim_id else "",
    )


def validate_records(data):
    """Check that Candidates, Modules, Constructs and Pairs reference matching sequences."""
    for accession, candidate in data["candidates"].items():
        expected = {
            m.module_id
            for m in data["modules"].values()
            if m.parent_protein == accession
        }
        if set(candidate.module_ids) != expected or len(candidate.module_ids) != len(
            expected
        ):
            raise ValueError(f"Candidate/module references disagree: {accession}")
    for construct in data["constructs"].values():
        module = data["modules"][construct.module_id]
        candidate = data["candidates"][module.parent_protein]
        if sequence_slice(candidate.sequence, construct.interval) != construct.sequence:
            raise ValueError(f"Construct is not canonical: {construct.construct_id}")
        left = module.final_interval[0] - construct.interval[0]
        right = construct.interval[1] - module.final_interval[1]
        if (left, right) != (construct.extension_left, construct.extension_right):
            raise ValueError(
                f"Construct extension coordinates disagree: {construct.construct_id}"
            )
    for pair in data["pairs"].values():
        if pair.bait_id not in data["baits"]:
            raise ValueError(f"Unknown bait: {pair.pair_id}")
        module = data["modules"][pair.module_id]
        base = data["constructs"][pair.base_construct_id]
        if (
            base.interval != module.final_interval
            or base.extension_left
            or base.extension_right
        ):
            raise ValueError(
                f"Pair base construct disagrees with module: {pair.pair_id}"
            )
        if len(pair.construct_ids) != len(set(pair.construct_ids)) or any(
            data["constructs"][cid].module_id != pair.module_id
            for cid in pair.construct_ids
        ):
            raise ValueError(f"Invalid construct links: {pair.pair_id}")


def validate_models(data, models):
    linked = []
    for pair in data["pairs"].values():
        linked.extend(pair.model_ids)
        for mid in pair.model_ids:
            if mid not in models:
                raise ValueError(f"Unknown model reference: {mid}")
            model = models[mid]
            if (
                model.pair_id != pair.pair_id
                or model.construct_id not in pair.construct_ids
            ):
                raise ValueError(f"Invalid model/construct link: {mid}")
    if len(linked) != len(set(linked)) or set(linked) != set(models):
        raise ValueError("Pair/model references are incomplete or duplicated")


def build_pairs(baits: dict, modules: dict) -> dict:
    pairs = {}
    for bait in baits.values():
        for module in modules.values():
            pair_id = f"{module.module_id}_{bait.bait_id}"
            if pair_id in pairs:
                raise ValueError(f"Pair ID collision: {pair_id}")
            pair = Pair(
                pair_id, bait.bait_id, module.module_id, [f"{module.module_id}_base"]
            )
            pairs[pair_id] = pair
    return pairs


ENTITY_TYPES = {
    "baits": Bait,
    "candidates": Candidate,
    "modules": Module,
    "constructs": Construct,
    "pairs": Pair,
    "models": Model,
}


def residue_list(value) -> set[int]:
    if value is None or str(value) in {"", "nan"}:
        return set()
    try:
        return {int(item) for item in str(value).split(",") if item.strip()}
    except ValueError as error:
        raise ValueError(f"Malformed residue list: {value!r}") from error
