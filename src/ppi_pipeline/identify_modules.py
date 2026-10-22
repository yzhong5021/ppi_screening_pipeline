"""Run Chainsaw, AIUPred, ELM, InterPro and optionally DeepTMHMM; create Modules objects."""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import requests

from .records import (
    Construct,
    Module,
    Region,
    annotation_metadata,
    clean_name,
    fingerprint,
    module_columns,
    module_identity,
    read_json,
    read_tsv,
    sequence_slice,
    write_json,
    write_tsv,
)

VALID_INTERPRO_DBS = {"pfam", "prosite", "smart", "cathgene3d", "hamap"}


def module_sequence(sequence, region):
    return sequence[region.to_slice()]


def request_json(session, url, **kwargs):
    """Query an annotation endpoint, retrying rate limits and temporary server errors."""
    for attempt in range(5):
        response = session.get(url, timeout=90, **kwargs)
        if response.status_code not in {429, 500, 502, 503, 504}:
            break
        if attempt < 4:
            time.sleep(5 * (attempt + 1))
    response.raise_for_status()
    return {} if response.status_code == 204 else response.json()


def discover_annotations(config, data):
    """Run Chainsaw, query InterPro, AIUPred and ELM; save annotations per protein."""
    from .process_inputs import (
        canonical_chopping,
        pdb_sequence,
        structure_positions,
    )

    work = config["work_dir"]
    parameters = config["module_identification"]
    directory = work / "annotations"
    directory.mkdir(parents=True, exist_ok=True)
    # Segment parent structures with Chainsaw before combining domain annotations.
    predictions = work / "chainsaw_predictions.tsv"
    previous = (
        {row["chain_id"]: row for row in read_tsv(predictions)}
        if predictions.is_file()
        else {}
    )
    saved = {
        accession: read_json(directory / f"{accession}.json")
        if (directory / f"{accession}.json").is_file()
        else {}
        for accession in data["candidates"]
    }
    sequences = {}
    structures = {}
    missing = []
    for candidate in data["candidates"].values():
        if candidate.structure_path is None:
            raise ValueError(f"Missing segmentation structure: {candidate.uniprot_id}")
        accession = candidate.uniprot_id
        sequences[accession] = pdb_sequence(candidate.structure_path)
        structures[accession] = hashlib.sha256(
            candidate.structure_path.read_bytes()
        ).hexdigest()
        if (
            previous.get(accession, {}).get("sequence_md5")
            != hashlib.md5(sequences[accession].encode()).hexdigest()
            or saved[accession].get("structure_sha256") != structures[accession]
        ):
            missing.append(candidate)
    if missing:
        if predictions.is_file():
            stale = {candidate.uniprot_id for candidate in missing}
            write_tsv(
                predictions, [row for key, row in previous.items() if key not in stale]
            )
        tools = config["tools"]
        script = Path(tools["chainsaw_script"])
        if not script.is_file():
            raise FileNotFoundError(f"Chainsaw script missing: {script}")
        with tempfile.TemporaryDirectory(dir=work) as temporary:
            for candidate in missing:
                accession = candidate.uniprot_id
                saved[accession]["structure_sha256"] = structures[accession]
                write_json(directory / f"{accession}.json", saved[accession])
                (
                    Path(temporary)
                    / f"{candidate.uniprot_id}{candidate.structure_path.suffix}"
                ).symlink_to(candidate.structure_path.resolve())
            command = [
                *tools.get(
                    "chainsaw_runner", ["conda", "run", "-n", "chainsaw", "python"]
                ),
                str(script),
                "--structure_directory",
                temporary,
                "--output",
                str(predictions),
                "--append",
            ]
            subprocess.run(
                command,
                check=True,
                cwd=script.parent,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
    mapped = []
    seen = set()
    for row in read_tsv(predictions):
        candidate = data["candidates"].get(row["chain_id"])
        if candidate is None:
            continue
        accession = candidate.uniprot_id
        if accession in seen:
            raise ValueError(f"Duplicate Chainsaw output: {accession}")
        if (
            row["sequence_md5"]
            != hashlib.md5(sequences[accession].encode()).hexdigest()
        ):
            raise ValueError(f"Chainsaw sequence mismatch: {accession}")
        seen.add(accession)
        row = dict(row, accession=candidate.uniprot_id)
        positions = structure_positions(candidate, sequences[accession])
        row["chopping"] = canonical_chopping(row["chopping"], positions)
        mapped.append(row)
        if saved[accession].get("raw", {}).get("chainsaw") != [row]:
            saved[accession].setdefault("raw", {})["chainsaw"] = [row]
            write_json(directory / f"{accession}.json", saved[accession])
    if seen != set(data["candidates"]):
        raise ValueError(
            f"Missing Chainsaw output: {sorted(set(data['candidates']) - seen)}"
        )
    domains = {}
    for row in parse_chainsaw_domains(mapped):
        domains.setdefault(row["accession"], []).append(row)
    session = requests.Session()  # persistent connection for queries for speed
    session.headers["User-Agent"] = "ppi-screening-project/0.1"
    output = {}
    for candidate in data["candidates"].values():
        accession = candidate.uniprot_id
        cache = directory / f"{accession}.json"
        signature = fingerprint(
            dict(
                sequence=candidate.sequence,
                parameters={
                    key: value
                    for key, value in parameters.items()
                    if key
                    not in {
                        "elm_flank",
                        "min_domain_length",
                        "interpro_chainsaw_coverage",
                    }
                },
            )
        )
        if saved[accession].get("signature") == signature:
            annotations = saved[accession]["annotations"]
            current_domains = domains.get(accession, []) + [
                row for row in annotations["domains"] if row["source"] == "interpro"
            ]
            if annotations["domains"] != current_domains:
                annotations["domains"] = current_domains
                write_json(cache, saved[accession])
            output[accession] = annotations
            continue
        logging.getLogger(__name__).info("RUN annotations %s", accession)
        url = (
            f"https://www.ebi.ac.uk/interpro/api/entry/all/protein/uniprot/{accession}"
        )
        interpro = []
        while url:
            response = request_json(session, url)
            interpro.extend(response.get("results", []))
            url = response.get("next")
        interpro_rows = parse_interpro_results(accession, interpro)
        response = request_json(
            session,
            "https://aiupred.elte.hu/rest_api",
            params={
                "accession": accession,
                "smoothing": "default",
                "analysis_type": "binding",
            },
        )
        scores = dict(
            disorder=[float(v) for v in response.get("AIUPred", [])],
            binding=[float(v) for v in response.get("AIUPred-binding", [])],
        )
        if any(len(values) != candidate.length for values in scores.values()):
            raise ValueError(f"AIUPred canonical sequence length mismatch: {accession}")
        binding = []
        elm = []
        raw_elm = {}
        intervals = iupred_binding_regions(
            scores,
            int(parameters.get("idr_min_length", 10)),
            float(parameters.get("disorder_threshold", 0.5)),
            float(parameters.get("binding_threshold", 0.5)),
            int(parameters.get("binding_gap_tolerance", 20)),
        )
        for index, (region, mean_binding) in enumerate(intervals, 1):
            binding.append(
                dict(
                    accession=accession,
                    idr_index=index,
                    start=region.start,
                    end=region.end,
                    length=region.length,
                    mean_binding=mean_binding,
                )
            )
            sequence = candidate.sequence[region.to_slice()]
            for attempt in range(3):
                result = session.get(
                    f"http://elm.eu.org/start_search/{sequence}", timeout=90
                )
                if result.status_code != 429:
                    break
                if attempt < 2:
                    time.sleep(max(65, float(result.headers.get("Retry-After", 0))))
            result.raise_for_status()
            raw_elm[f"{region.start}-{region.end}"] = result.text
            elm.extend(parse_elm_tsv(accession, region, result.text))
            time.sleep(61)
        annotations = dict(
            domains=domains.get(accession, []) + interpro_rows, binding=binding, elm=elm
        )
        write_json(
            cache,
            dict(
                signature=signature,
                structure_sha256=structures[accession],
                annotations=annotations,
                raw=dict(
                    interpro=interpro,
                    aiupred=response,
                    elm=raw_elm,
                    chainsaw=saved[accession]["raw"]["chainsaw"],
                ),
            ),
        )
        output[accession] = annotations
    return output


def call_modules(candidates, annotations, parameters):
    """Combine domain predictions and IDR/SLiM intervals into Modules and base Constructs."""

    all_rows = []
    for accession, candidate in candidates.items():
        records = {
            accession: {
                **candidate.metadata,
                "accession": accession,
                "sequence": candidate.sequence,
                "length": candidate.length,
                "gene_name": candidate.gene_name,
                "gene_name_safe": candidate.metadata.get("gene_name_safe")
                or clean_name(candidate.gene_name or accession, max_len=40),
                "protein_name": candidate.metadata.get("protein_name", accession),
                "protein_name_safe": candidate.metadata.get("protein_name_safe")
                or clean_name(candidate.metadata.get("protein_name", accession)),
                "group": candidate.metadata.get("group", "test"),
            }
        }
        raw_domains = annotations[accession]["domains"]
        binding = annotations[accession]["binding"]
        motifs = annotations[accession]["elm"]
        domain_rows = merge_domain_predictions(
            raw_domains,
            int(parameters.get("min_domain_length", 30)),
            float(parameters.get("interpro_chainsaw_coverage", 0.5)),
        )
        domains = domain_boundaries(domain_rows)
        domain_modules = annotate_modules(domain_rows, records, "domain", "d")
        slim = []
        for row in motifs:
            motif = Region(int(row["start"]), int(row["end"]))
            region = extend_elm_region(
                motif,
                int(records[row["accession"]]["length"]),
                domains.get(row["accession"], []),
                int(parameters.get("elm_flank", 10)),
            )
            slim.append(
                dict(
                    accession=row["accession"],
                    idr_source="elm",
                    idr_index=row["elm_identifier"],
                    start=region.start,
                    end=region.end,
                    length=region.length,
                    motif_start=motif.start,
                    motif_end=motif.end,
                    parent_start=row["parent_start"],
                    parent_end=row["parent_end"],
                    mean_binding="",
                )
            )
        binding_modules = [
            dict(
                row,
                idr_source="aiupred_binding",
                parent_start=row["start"],
                parent_end=row["end"],
            )
            for row in binding
        ]
        idr_modules = annotate_modules(binding_modules + slim, records, "idr", "i")
        all_rows.extend(domain_modules + idr_modules)
    for candidate in candidates.values():
        candidate.module_ids = []
    return module_records(all_rows, candidates)


def parse_interpro_results(
    accession: str, results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        metadata = result.get("metadata", {})
        db = str(metadata.get("source_database") or "").lower()
        if db not in VALID_INTERPRO_DBS:
            continue
        entry_acc = str(metadata.get("accession") or "")
        entry_name = str(metadata.get("name") or entry_acc or "domain")
        for protein in result.get("proteins", []):
            for loc in protein.get("entry_protein_locations", []):
                for fragment in loc.get("fragments", []):
                    start = fragment.get("start")
                    end = fragment.get("end")
                    if start is None or end is None:
                        continue
                    rows.append(
                        {
                            "accession": accession,
                            "source": "interpro",
                            "source_db": db,
                            "entry_accession": entry_acc,
                            "entry_name": entry_name,
                            "start": int(start),
                            "end": int(end),
                            "length": int(end) - int(start) + 1,
                        }
                    )
    return rows


def iupred_binding_regions(
    scores: dict[str, list[float]],
    min_len: int = 10,
    disorder_threshold: float = 0.5,
    binding_threshold: float = 0.5,
    gap_tolerance: int = 20,
) -> list[tuple[Region, float]]:
    disorder = scores["disorder"]
    binding = scores["binding"]
    valid = [
        idx + 1
        for idx, (d_score, b_score) in enumerate(zip(disorder, binding))
        if d_score >= disorder_threshold and b_score >= binding_threshold
    ]
    if not valid:
        return []
    intervals: list[Region] = []
    start = valid[0]
    prev = valid[0]
    for residue in valid[1:]:
        if residue - prev > gap_tolerance + 1:
            intervals.append(Region(start, prev))
            start = residue
        prev = residue
    intervals.append(Region(start, prev))

    out: list[tuple[Region, float]] = []
    for region in intervals:
        if region.length < min_len:
            continue
        mean_binding = sum(binding[region.start - 1 : region.end]) / region.length
        out.append((region, mean_binding))
    return out


def parse_elm_tsv(accession: str, parent: Region, text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not text.strip():
        return rows
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    if not {"elm_identifier", "start", "stop"}.issubset(reader.fieldnames or []):
        raise ValueError(
            f"ELM TSV requires elm_identifier, start and stop: {accession}"
        )
    for row in reader:
        elm_id = row.get("elm_identifier", "")
        if not (
            elm_id.startswith("DOC")
            or elm_id.startswith("LIG")
            or "DOC" in elm_id
            or "LIG" in elm_id
        ):
            continue
        relative = Region(int(row["start"]), int(row["stop"]))
        if relative.end > parent.length:
            raise ValueError(f"ELM motif outside its submitted region: {accession}")
        start = parent.start + relative.start - 1
        end = parent.start + relative.end - 1
        rows.append(
            {
                "accession": accession,
                "parent_start": parent.start,
                "parent_end": parent.end,
                "elm_identifier": elm_id,
                "start": start,
                "end": end,
                "length": end - start + 1,
                "is_annotated": row.get("is_annotated", ""),
                "is_phiblastmatch": row.get("is_phiblastmatch", ""),
            }
        )
    return rows


def parse_chainsaw_domains(predictions: list[dict]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in predictions:
        accession = row["accession"]
        chopping = row["chopping"]
        if not chopping or chopping == "NULL":
            continue
        for idx, domain_string in enumerate(chopping.split(","), start=1):
            pieces = [
                Region(*map(int, segment.split("-", 1)))
                for segment in domain_string.split("_")
            ]
            region = Region(min(p.start for p in pieces), max(p.end for p in pieces))
            rows.append(
                {
                    "accession": accession,
                    "source": "chainsaw",
                    "source_db": "chainsaw",
                    "entry_accession": f"chainsaw_{idx}",
                    "entry_name": f"Chainsaw {idx}",
                    "start": region.start,
                    "end": region.end,
                    "length": region.length,
                    "confidence": row.get("confidence", ""),
                }
            )
    return rows


def overlap_length(a: Region, b: Region) -> int:
    start = max(a.start, b.start)
    end = min(a.end, b.end)
    return max(0, end - start + 1)


def domain_row_region(row: dict[str, Any]) -> Region:
    return Region(int(row["start"]), int(row["end"]))


def summarize_domain_group(
    accession: str,
    domain_index: int,
    region: Region,
    group: list[dict[str, Any]],
) -> dict[str, Any]:
    source_methods = sorted({r["source"] for r in group})
    source_dbs = sorted({r["source_db"] for r in group if r.get("source_db")})
    names = sorted({r["entry_name"] for r in group if r.get("entry_name")})
    return {
        "accession": accession,
        "domain_index": domain_index,
        "start": region.start,
        "end": region.end,
        "length": region.length,
        "source_methods": ",".join(source_methods),
        "source_dbs": ",".join(source_dbs),
        "source_names": "; ".join(names),
    }


def merge_interpro_only_domains(
    rows: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for row in sorted(rows, key=lambda r: (int(r["start"]), int(r["end"]))):
        region = domain_row_region(row)
        placed = False
        for group in groups:
            group_region = Region(
                min(int(r["start"]) for r in group),
                max(int(r["end"]) for r in group),
            )
            if region.overlaps(group_region):
                group.append(row)
                placed = True
                break
        if not placed:
            groups.append([row])
    return groups


def merge_domain_predictions(
    rows: list[dict[str, Any]], min_len: int, interpro_chainsaw_coverage: float = 0.5
) -> list[dict[str, Any]]:
    by_acc: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("source") == "interpro" or int(row["length"]) >= min_len:
            by_acc.setdefault(row["accession"], []).append(row)

    merged_rows: list[dict[str, Any]] = []
    for accession, acc_rows in by_acc.items():
        chainsaw_rows = sorted(
            [row for row in acc_rows if row.get("source") == "chainsaw"],
            key=lambda r: (
                int(r["start"]),
                int(r["end"]),
                str(r.get("entry_accession", "")),
            ),
        )
        interpro_rows = sorted(
            [row for row in acc_rows if row.get("source") == "interpro"],
            key=lambda r: (
                int(r["start"]),
                int(r["end"]),
                str(r.get("entry_accession", "")),
            ),
        )
        chainsaw_groups: list[list[dict[str, Any]]] = [[row] for row in chainsaw_rows]
        isolated_interpro: list[dict[str, Any]] = []

        for interpro_row in interpro_rows:
            interpro_region = domain_row_region(interpro_row)
            best_idx: int | None = None
            best_key = (0.0, 0.0, 0, 0)
            for idx, chainsaw_row in enumerate(chainsaw_rows):
                chainsaw_region = domain_row_region(chainsaw_row)
                overlap = overlap_length(interpro_region, chainsaw_region)
                if overlap == 0:
                    continue
                interpro_coverage = overlap / interpro_region.length
                chainsaw_coverage = overlap / chainsaw_region.length
                key = (
                    interpro_coverage,
                    chainsaw_coverage,
                    overlap,
                    -chainsaw_region.length,
                )
                if key > best_key:
                    best_key = key
                    best_idx = idx
            if (
                best_idx is not None
                and best_key[0] >= interpro_chainsaw_coverage
                and best_key[1] >= interpro_chainsaw_coverage
            ):
                chainsaw_groups[best_idx].append(interpro_row)
            else:
                isolated_interpro.append(interpro_row)

        provisional_rows: list[tuple[Region, list[dict[str, Any]]]] = []
        for group in chainsaw_groups:
            chainsaw_region = domain_row_region(group[0])
            provisional_rows.append((chainsaw_region, group))
        for group in merge_interpro_only_domains(isolated_interpro):
            interpro_region = Region(
                min(int(r["start"]) for r in group),
                max(int(r["end"]) for r in group),
            )
            provisional_rows.append((interpro_region, group))

        for group_idx, (region, group) in enumerate(
            sorted(
                provisional_rows,
                key=lambda item: (
                    item[0].start,
                    item[0].end,
                    ",".join(sorted(r["source"] for r in item[1])),
                ),
            ),
            start=1,
        ):
            merged_rows.append(
                summarize_domain_group(accession, group_idx, region, group)
            )
    return merged_rows


def domain_boundaries(rows: list[dict[str, Any]]) -> dict[str, list[Region]]:
    boundaries: dict[str, list[Region]] = {}
    for row in rows:
        boundaries.setdefault(row["accession"], []).append(domain_row_region(row))
    return boundaries


def extend_elm_region(
    motif: Region,
    protein_len: int,
    domains: list[Region],
    flank: int,
) -> Region:
    start = max(1, motif.start - flank)
    end = min(protein_len, motif.end + flank)
    for domain in domains:
        if domain.end < motif.start:
            start = max(start, domain.end + 1)
        if domain.start > motif.end:
            end = min(end, domain.start - 1)
    return Region(start, end)


def make_module_name(
    record: dict[str, Any], prefix: str, index: int, used: set[str]
) -> str:
    base = clean_name(
        f"{record['gene_name_safe']}_{prefix}{index}",
        fallback=f"{prefix}{index}",
        max_len=80,
    )
    name = base
    suffix = 2
    while name in used:
        name = clean_name(
            f"{base}_{suffix}", fallback=f"{prefix}{index}_{suffix}", max_len=90
        )
        suffix += 1
    used.add(name)
    return name


def annotate_modules(
    rows: list[dict[str, Any]],
    records: dict[str, dict[str, Any]],
    module_type: str,
    prefix: str,
) -> list[dict[str, Any]]:
    used: set[str] = set()
    modules: list[dict[str, Any]] = []
    counters: dict[str, int] = {}

    for row in sorted(
        rows,
        key=lambda r: (
            records[r["accession"]]["group"],
            r["accession"],
            int(r["start"]),
            int(r["end"]),
        ),
    ):
        accession = row["accession"]
        record = records[accession]
        region = Region(int(row["start"]), int(row["end"]))
        counters[accession] = counters.get(accession, 0) + 1
        module_name = make_module_name(record, prefix, counters[accession], used)
        sequence = module_sequence(record["sequence"], region)
        module_row = {
            "module_name": module_name,
            "module_type": module_type,
            "accession": accession,
            "group": record["group"],
            "gene_name": record["gene_name"],
            "gene_name_safe": record["gene_name_safe"],
            "protein_name": record["protein_name"],
            "protein_name_safe": record["protein_name_safe"],
            "start": region.start,
            "end": region.end,
            "length": region.length,
            "sequence": sequence,
            **{
                k: v
                for k, v in row.items()
                if k not in {"accession", "start", "end", "length"}
            },
        }
        modules.append(module_row)
    return modules


def topology_eligibility(bait, module, candidate):
    """Compare the module compartment with bait topology"""
    membrane = {
        "tmhelix",
        "transmembrane",
        "signal",
        "signal_peptide",
        "signal_peptide_region",
    }
    if bait.bait_topology == "unknown" or not any(
        row.get("state", "").lower() in membrane for row in candidate.topology
    ):
        return None
    known = []
    for row in candidate.topology:
        state = row.get("state", "").lower()
        if (
            int(row["start"]) <= module.final_interval[0]
            and int(row["end"]) >= module.final_interval[1]
        ):
            if state in {"outside", "extracellular"}:
                known.append("extracellular")
            elif state in {"inside", "intracellular"}:
                known.append("intracellular")
    if len(set(known)) != 1:
        return None
    return known[0] == bait.bait_topology


def prepare_topology(config, data):
    """Run DeepTMHMM and attach its topology intervals to each Candidate."""
    import subprocess

    from .records import atomic_text

    enabled = config.get("deeptmhmm", {}).get("enabled", False) or config.get(
        "filter_topology", False
    )
    if not enabled or not data["candidates"]:
        return
    directory = config["work_dir"] / "topology"
    directory.mkdir(parents=True, exist_ok=True)
    fasta = "".join(
        f">{candidate.uniprot_id}\n{candidate.sequence}\n"
        for candidate in data["candidates"].values()
    )
    complete = directory / "complete.json"
    table = directory / "regions.tsv"
    cached = (
        complete.is_file()
        and table.is_file()
        and read_json(complete)["input"] == fingerprint(fasta)
    )
    if cached:
        rows = read_tsv(table)
    else:
        command = [
            *config.get("deeptmhmm", {}).get(
                "runner",
                ["conda", "run", "-n", "deeptmhmm", "biolib", "run", "DTU/DeepTMHMM"],
            ),
            "--fasta",
            "input.fasta",
        ]
        rows = []
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            temporary = Path(temporary)
            atomic_text(temporary / "input.fasta", fasta)
            subprocess.run(command, cwd=temporary, check=True)
            for path in sorted(temporary.rglob("*.gff*")):
                rows.extend(parse_gff(path))
            sequences = {
                key: candidate.sequence for key, candidate in data["candidates"].items()
            }
            for path in sorted(temporary.rglob("*3line*")):
                rows.extend(parse_3line(path, sequences))
            for row in rows:
                row["source_file"] = Path(row["source_file"]).name
    observed = {row["accession"] for row in rows}
    expected = set(data["candidates"])
    if observed != expected:
        raise ValueError(
            f"DeepTMHMM output coverage mismatch: missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}"
        )
    for row in rows:
        candidate = data["candidates"][row["accession"]]
        if not 1 <= int(row["start"]) <= int(row["end"]) <= candidate.length:
            raise ValueError(
                f"DeepTMHMM coordinates outside canonical sequence: {candidate.uniprot_id}"
            )
    if not cached:
        write_tsv(table, rows)
        atomic_text(directory / "input.fasta", fasta)
        write_json(complete, dict(input=fingerprint(fasta)))
    for candidate in data["candidates"].values():
        candidate.topology = [
            row for row in rows if row["accession"] == candidate.uniprot_id
        ]


def module_records(rows: list[dict], candidates: dict) -> tuple[dict, dict]:
    modules, constructs = {}, {}
    for row in rows:
        name = module_identity(row["accession"], row["module_name"])
        if name in modules:
            raise ValueError(f"Duplicate module identity: {name}")
        candidate = candidates[row["accession"]]
        candidate.metadata.setdefault("protein_name", row.get("protein_name", ""))
        candidate.metadata.setdefault("group", row.get("group", "test"))
        bounds = (int(row["start"]), int(row["end"]))
        sequence = sequence_slice(candidate.sequence, bounds)
        if sequence != row["sequence"]:
            raise ValueError(f"Canonical module sequence mismatch: {name}")
        raw = (
            (int(row["motif_start"]), int(row["motif_end"]))
            if row.get("motif_start")
            else bounds
        )
        annotations = dict(row)
        modules[name] = Module(
            name,
            candidate.uniprot_id,
            row["module_type"],
            raw,
            bounds,
            (row.get("source_methods") or row.get("idr_source") or "").split(","),
            row.get("source_names", ""),
            row.get("idr_index") if row.get("idr_source") == "elm" else None,
            {},
        )
        construct_id = f"{name}_base"
        constructs[construct_id] = Construct(construct_id, name, bounds, sequence)
        modules[name].metadata = annotation_metadata(
            annotations, module_columns(modules[name], candidate), name
        )
        candidate.module_ids.append(name)
    return modules, constructs


def accession_from_label(label: str) -> str:
    label = label.strip()
    label = label.split(" | ", 1)[0]
    parts = [part.strip() for part in label.split("|")]
    if len(parts) >= 2:
        return parts[1]
    return label.split()[0]


def parse_gff(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            accession = accession_from_label(parts[0])
            if len(parts) >= 4 and parts[2].isdigit() and parts[3].isdigit():
                state = parts[1].strip().lower().replace(" ", "_")
                start = int(parts[2])
                end = int(parts[3])
            elif len(parts) >= 5 and parts[3].isdigit() and parts[4].isdigit():
                state = parts[2].strip().lower().replace(" ", "_")
                start = int(parts[3])
                end = int(parts[4])
            else:
                continue
            rows.append(
                {
                    "accession": accession,
                    "start": start,
                    "end": end,
                    "state": state,
                    "source_file": str(path),
                }
            )
    return rows


def parse_3line(path: Path, sequences=None) -> list[dict]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    rows: list[dict] = []
    if len(lines) % 3:
        raise ValueError(f"Incomplete DeepTMHMM 3-line output: {path}")
    idx = 0
    while idx + 2 < len(lines):
        header = lines[idx]
        sequence = lines[idx + 1]
        topology = lines[idx + 2]
        idx += 3
        if not header.startswith(">"):
            raise ValueError(f"Invalid DeepTMHMM header: {path}")
        accession = accession_from_label(header[1:])
        if not sequence or len(sequence) != len(topology):
            raise ValueError(
                f"DeepTMHMM sequence/topology length mismatch: {accession}"
            )
        if sequences is not None and sequences.get(accession) != sequence:
            raise ValueError(f"DeepTMHMM canonical sequence mismatch: {accession}")
        start = 1
        current = topology[0]
        for pos, symbol in enumerate(topology[1:], start=2):
            if symbol == current:
                continue
            rows.append(
                {
                    "accession": accession,
                    "start": start,
                    "end": pos - 1,
                    "state": TOPOLOGY_SYMBOLS.get(current, current).lower(),
                    "source_file": str(path),
                }
            )
            start = pos
            current = symbol
        rows.append(
            {
                "accession": accession,
                "start": start,
                "end": len(topology),
                "state": TOPOLOGY_SYMBOLS.get(current, current).lower(),
                "source_file": str(path),
            }
        )
    return rows


TOPOLOGY_SYMBOLS = {
    "O": "outside",
    "I": "inside",
    "M": "tmhelix",
    "S": "signal",
    "P": "periplasmic",
}
