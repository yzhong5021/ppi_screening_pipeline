"""Run full-query MSA searches and crop paired MSAs to each construct."""

from __future__ import annotations

import logging
import os
import subprocess

from .records import atomic_text, fingerprint, read_tsv

LOG = logging.getLogger(__name__)
MSA_FIELDS = ["msa_path", "sha256", "bait_id", "accession"]


def validate_a3m(text: str, bait_sequence: str, candidate_sequence: str):
    """Check the two-chain A3M header, aligned row lengths and canonical query sequence."""
    lengths, cardinalities, entries = parse_a3m(text)
    if lengths != [len(bait_sequence), len(candidate_sequence)] or cardinalities != [
        1,
        1,
    ]:
        raise ValueError(
            "MSA chain lengths/cardinalities do not match the intended complex"
        )
    for header, sequence in entries:
        if sum(not is_a3m_insertion(char) for char in sequence) != sum(lengths):
            raise ValueError(f"Incomplete or overlong aligned row: {header}")
    query = split_a3m_sequence_by_aligned_lengths(entries[0][1], lengths)
    if [ungapped_aligned_sequence(part) for part in query] != [
        bait_sequence,
        candidate_sequence,
    ]:
        raise ValueError("MSA query differs from the canonical bait or construct")
    return lengths, cardinalities, entries


def crop_msa(
    text, bait_sequence, parent_sequence, bounds, construct_sequence, query_name
):
    """Crop paired alignment columns to the exact canonical construct sequence."""
    from .records import sequence_slice

    lengths, cardinalities, entries = validate_a3m(text, bait_sequence, parent_sequence)
    start, end = bounds
    if sequence_slice(parent_sequence, bounds) != construct_sequence:
        raise ValueError(f"Canonical construct sequence mismatch: {query_name}")
    out = [f"#{lengths[0]},{end - start + 1}\t{cardinalities[0]},{cardinalities[1]}"]
    for index, (header, sequence) in enumerate(entries):
        bait, candidate = split_a3m_sequence_by_aligned_lengths(sequence, lengths)
        cropped = slice_a3m_aligned_region(candidate, start, end)
        out.extend([f">{query_name}" if index == 0 else header, bait + cropped])
    result = "\n".join(out) + "\n"
    validate_a3m(result, bait_sequence, construct_sequence)
    return result


def is_a3m_insertion(char: str) -> bool:
    return "a" <= char <= "z"


def parse_a3m(text: str) -> tuple[list[int], list[int], list[tuple[str, str]]]:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not raw_lines or not raw_lines[0].startswith("#"):
        raise ValueError(
            "Expected ColabFold complex A3M with '#lenA,lenB\\tcardA,cardB' header"
        )
    try:
        lengths_text, cardinality_text = raw_lines[0][1:].split("\t", 1)
        lengths = [int(value) for value in lengths_text.split(",")]
        cardinalities = [int(value) for value in cardinality_text.split(",")]
    except ValueError as exc:
        raise ValueError(f"Invalid ColabFold A3M header: {raw_lines[0]}") from exc
    entries: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for line in raw_lines[1:]:
        if line.startswith(">"):
            if header is not None:
                entries.append((header, "".join(chunks)))
            header = line
            chunks = []
        else:
            chunks.append("".join(line.split()))
    if header is not None:
        entries.append((header, "".join(chunks)))
    if not entries:
        raise ValueError("A3M contained no sequence entries")
    return lengths, cardinalities, entries


def split_a3m_sequence_by_aligned_lengths(
    sequence: str, lengths: list[int]
) -> list[str]:
    segments: list[str] = []
    start = 0
    aligned_count = 0
    segment_idx = 0
    for idx, char in enumerate(sequence):
        if is_a3m_insertion(char):
            continue
        aligned_count += 1
        if aligned_count == lengths[segment_idx]:
            segments.append(sequence[start : idx + 1])
            segment_idx += 1
            start = idx + 1
            aligned_count = 0
            if segment_idx == len(lengths):
                break
    if len(segments) != len(lengths):
        raise ValueError(
            f"A3M sequence has {len(segments)} chain segments, expected {len(lengths)} "
            f"from lengths {lengths}"
        )
    return segments


def slice_a3m_aligned_region(sequence: str, start: int, end: int) -> str:
    out: list[str] = []
    aligned_pos = 0
    keep_insertions_after_previous_column = False
    for char in sequence:
        if is_a3m_insertion(char):
            if keep_insertions_after_previous_column:
                out.append(char)
            continue
        aligned_pos += 1
        if aligned_pos > end:
            break
        keep_insertions_after_previous_column = start <= aligned_pos <= end
        if keep_insertions_after_previous_column:
            out.append(char)
    return "".join(out)


def ungapped_aligned_sequence(sequence: str) -> str:
    return "".join(
        char for char in sequence if not is_a3m_insertion(char) and char != "-"
    )


def changed_inputs(config, data, models):
    """Return affected pairs and current MSA fingerprints without committing them."""
    import hashlib

    path = config["work_dir"] / "msa_inputs.tsv"
    previous = (
        {row["msa_path"]: row["sha256"] for row in read_tsv(path)}
        if path.is_file()
        else {}
    )
    inputs = {}
    for model in models.values():
        if model.method != "afm" or model.msa_path is None:
            continue
        pair = data["pairs"][model.pair_id]
        accession = data["modules"][pair.module_id].parent_protein
        inputs.setdefault(model.msa_path, (pair.bait_id, accession))
    rows = []
    changed = set()
    for msa, (bait_id, accession) in inputs.items():
        if not msa.is_file():
            raise FileNotFoundError(f"Retained full-sequence MSA missing: {msa}")
        text = msa.read_text()
        digest = hashlib.sha256(text.encode()).hexdigest()
        if previous.get(str(msa)) != digest:
            validate_a3m(
                text,
                data["baits"][bait_id].sequence,
                data["candidates"][accession].sequence,
            )
            if str(msa) in previous:
                changed.update(
                    pair.pair_id
                    for pair in data["pairs"].values()
                    if pair.bait_id == bait_id
                    and data["modules"][pair.module_id].parent_protein == accession
                )
        rows.append(
            dict(msa_path=str(msa), sha256=digest, bait_id=bait_id, accession=accession)
        )
    return changed, rows


def prepare_msas(config, data):
    """Run ColabFold --msa-only for missing full bait/candidate queries and return their paths."""
    found = {}
    binary = config["colabfold"]["binary"]
    for bait in data["baits"].values():
        directory = config["work_dir"] / "msas" / bait.bait_id
        directory.mkdir(parents=True, exist_ok=True)
        missing = []
        for candidate in data["candidates"].values():
            # Find the full paired MSA used by an existing model of this candidate and bait.
            imported = next(
                (
                    model.msa_path
                    for model in data.get("models", {}).values()
                    if model.msa_path
                    and model.pair_id in data["pairs"]
                    and data["pairs"][model.pair_id].bait_id == bait.bait_id
                    and data["modules"][
                        data["pairs"][model.pair_id].module_id
                    ].parent_protein
                    == candidate.uniprot_id
                ),
                None,
            )
            query = fingerprint((bait.sequence, candidate.sequence))[:12]
            path = directory / f"full_{candidate.uniprot_id}_{query}.a3m"
            legacy = directory / f"full_{candidate.uniprot_id}.a3m"
            if imported and imported.is_file():
                path = imported
            elif not path.is_file() and legacy.is_file():
                lengths, _, entries = parse_a3m(legacy.read_text())
                parts = split_a3m_sequence_by_aligned_lengths(entries[0][1], lengths)
                if [ungapped_aligned_sequence(part) for part in parts] == [
                    bait.sequence,
                    candidate.sequence,
                ]:
                    path = legacy
            if path.is_file():
                validate_a3m(path.read_text(), bait.sequence, candidate.sequence)
                found[(candidate.uniprot_id, bait.bait_id)] = path
            else:
                missing.append((candidate, path))
        if missing:
            fasta = directory / "missing.fasta"
            atomic_text(
                fasta,
                "".join(
                    f">{path.stem}\n{bait.sequence}:{candidate.sequence}\n"
                    for candidate, path in missing
                ),
            )
            command = [
                binary,
                str(fasta),
                str(directory),
                "--msa-only",
                "--msa-mode",
                "mmseqs2_uniref_env",
                "--pair-mode",
                "unpaired_paired",
                "--pair-strategy",
                "greedy",
            ]
            LOG.info(
                "RUN MSA %s: %d missing full-sequence queries",
                bait.bait_id,
                len(missing),
            )
            subprocess.run(
                command,
                check=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"},
            )
            for candidate, path in missing:
                validate_a3m(path.read_text(), bait.sequence, candidate.sequence)
                found[(candidate.uniprot_id, bait.bait_id)] = path
            fasta.unlink()
    return found
