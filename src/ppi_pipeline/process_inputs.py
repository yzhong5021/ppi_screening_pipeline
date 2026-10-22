"""Query UniProt and load candidate/bait inputs into Candidate and Bait objects.

Prepare parent resources and map their residues to canonical sequences."""

from __future__ import annotations

import logging
from pathlib import Path

import Bio.Align
import Bio.PDB
import requests

from .records import (
    Bait,
    Candidate,
    atomic_text,
    fingerprint,
    read_json,
    read_tsv,
    sequence_slice,
    unique,
    write_json,
)

LOG = logging.getLogger(__name__)


def prepare_inputs(config, frozen=None):
    """Read cached UniProt sequences or query UniProt, then create Candidate and Bait records."""
    work = config["work_dir"]
    path = work / "proteins.json"
    proteins = read_json(path) if path.is_file() else {}
    rows = candidate_rows(config["candidates_tsv"])
    bait_rows = read_json(config["baits_json"])
    wanted = list(
        dict.fromkeys(
            [row["accession"] for row in rows]
            + [row["uniprot_id"] for row in bait_rows]
        )
    )
    for accession in wanted:
        if accession in proteins:
            continue
        LOG.info("RUN UniProt %s", accession)
        value = fetch_protein(accession)
        proteins[accession] = value
        write_json(path, proteins)
    sequences = {accession: row["sequence"] for accession, row in proteins.items()}
    baits = load_baits(config["baits_json"], sequences)
    candidates = {}
    for row in rows:
        protein = proteins[row["accession"]]
        existing = (frozen or {}).get(row["accession"]) or (frozen or {}).get(
            protein["accession"]
        )
        resolved = existing.uniprot_id if existing else protein["accession"]
        if existing and protein["sequence"] != existing.sequence:
            raise ValueError(f"Frozen canonical sequence changed: {resolved}")
        if resolved in candidates:
            raise ValueError(f"Inputs resolve to duplicate accession: {resolved}")
        for key, expected in (
            ("sequence", protein["sequence"]),
            ("length", len(protein["sequence"])),
        ):
            if row.get(key) not in (None, "") and str(row[key]) != str(expected):
                raise ValueError(f"Conflicting {key}: {row['accession']}")
        candidates[resolved] = Candidate(
            resolved,
            row.get("gene_name") or protein.get("gene_name"),
            protein["sequence"],
            {
                **{
                    key: value
                    for key, value in {**protein, **row}.items()
                    if key not in {"accession", "gene_name", "sequence", "length"}
                },
                "input_accession": row["accession"],
                "resolved_accession": protein["accession"],
            },
        )
    return dict(baits=baits, candidates=candidates, modules={}, constructs={}, pairs={})


def prepare_parent_structures(config, data):
    """Download AFDB parents and map their sequences, or predict a monomer when absent."""
    from .records import atomic_text
    from .run_afm import predict_parent

    directory = config["work_dir"] / "parent_structures"
    directory.mkdir(parents=True, exist_ok=True)
    for candidate in data["candidates"].values():
        accession = candidate.uniprot_id
        path = directory / f"{accession}_afdb.pdb"
        if not path.exists():
            response = requests.get(
                f"https://alphafold.ebi.ac.uk/api/prediction/{accession}", timeout=90
            )
            if response.status_code != 404:
                response.raise_for_status()
            predictions = response.json() if response.status_code != 404 else []
            if predictions and predictions[0].get("pdbUrl"):
                download = requests.get(predictions[0]["pdbUrl"], timeout=120)
                download.raise_for_status()
                atomic_text(path, download.text)
        if path.is_file():
            structure_positions(candidate, pdb_sequence(path))
            candidate.structure_path = path
        else:
            candidate.structure_path = predict_parent(config, candidate)
            if pdb_sequence(candidate.structure_path) != candidate.sequence:
                raise ValueError(f"Parent monomer is not canonical: {accession}")


def load_baits(path: Path, sequences: dict | None = None) -> dict[str, Bait]:
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError("baits.json must contain a JSON list")
    baits = unique([Bait(**row) for row in data], "bait_id")
    for bait in baits.values():
        if sequences and bait.uniprot_id in sequences:
            sequence = sequences[bait.uniprot_id]
            if isinstance(sequence, dict):
                sequence = sequence["sequence"]
            if sequence_slice(sequence, bait.interval) != bait.sequence:
                raise ValueError(
                    f"Bait is not the stated canonical slice: {bait.bait_id}"
                )
    return baits


def candidate_rows(path: Path) -> list[dict]:
    rows = read_tsv(path)
    if not rows or "accession" not in rows[0]:
        raise ValueError(
            "Candidate TSV requires an accession header and at least one row"
        )
    accessions = [row["accession"] for row in rows]
    if any(not value for value in accessions) or len(set(accessions)) != len(
        accessions
    ):
        raise ValueError("Candidate accessions must be nonempty and unique")
    for row in rows:
        row.setdefault("group", "test")
        if row["group"] not in {"test", "positive"}:
            raise ValueError(
                f"Candidate group must be test or positive: {row['accession']}"
            )
    return rows


def fetch_protein(accession: str) -> dict:
    """Query UniProt for the canonical sequence or the explicitly requested isoform."""
    response = requests.get(
        f"https://rest.uniprot.org/uniprotkb/{accession.split('-')[0]}.json", timeout=90
    )
    response.raise_for_status()
    entry = response.json()
    sequence = entry["sequence"]["value"]
    if "-" in accession:
        response = requests.get(
            f"https://rest.uniprot.org/uniprotkb/{accession}.fasta", timeout=90
        )
        response.raise_for_status()
        sequence = "".join(response.text.splitlines()[1:])
    gene = (entry.get("genes") or [{}])[0].get("geneName", {}).get("value")
    description = entry.get("proteinDescription", {})
    protein = (
        description.get("recommendedName", {})
        .get("fullName", {})
        .get("value", accession)
    )
    return dict(
        accession=accession if "-" in accession else entry["primaryAccession"],
        query_accession=accession,
        gene_name=gene,
        protein_name=protein,
        sequence=sequence,
        length=len(sequence),
        source="UniProt REST",
        taxon_id=entry.get("organism", {}).get("taxonId"),
    )


AA_TO_LETTER = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "XLE": "J",
    "MSE": "M",
    "UNK": "X",
}


def pdb_sequence(path: Path) -> str:
    parser = (
        Bio.PDB.MMCIFParser(QUIET=True)
        if path.suffix.lower() == ".cif"
        else Bio.PDB.PDBParser(QUIET=True)
    )
    structure = parser.get_structure("parent", path)[0]
    chains = []
    for chain in structure:
        residues = [
            residue
            for residue in chain
            if "CA" in residue
            and (residue.id[0] == " " or residue.resname.upper() in AA_TO_LETTER)
        ]
        if residues:
            chains.append(residues)
    if len(chains) != 1:
        raise ValueError(f"Expected one protein chain in parent structure: {path}")
    return "".join(
        AA_TO_LETTER.get(residue.resname.upper(), "X") for residue in chains[0]
    )


def structure_positions(candidate, observed):
    """Map parent residues to canonical positions (and handle when AFDB structure and sequence don't match)
    """
    if observed == candidate.sequence:
        return tuple(range(1, candidate.length + 1))
    if not observed:
        raise ValueError(f"parent_sequence_mismatch:{candidate.uniprot_id}")
    aligner = Bio.Align.PairwiseAligner(
        mode="global",
        match_score=2,
        mismatch_score=-1,
        open_gap_score=-5,
        extend_gap_score=-1,
    )
    alignments = aligner.align(candidate.sequence, observed)
    alignment = next(alignments)
    if next(alignments, None) is not None:
        raise ValueError(f"ambiguous_parent_mapping:{candidate.uniprot_id}")
    positions = [None] * len(observed)
    for canonical_index, structure_index in alignment.indices.T:
        if canonical_index >= 0 and structure_index >= 0:
            if candidate.sequence[canonical_index] != observed[structure_index]:
                raise ValueError(f"parent_sequence_mismatch:{candidate.uniprot_id}")
            positions[structure_index] = int(canonical_index) + 1
    if not any(position is not None for position in positions):
        raise ValueError(f"parent_sequence_mismatch:{candidate.uniprot_id}")
    return tuple(positions)


def canonical_chopping(chopping, positions):
    """Fill in Chainsaw gaps and validate"""
    if not chopping or chopping == "NULL":
        return chopping
    domains = []
    for domain in chopping.split(","):
        segments = []
        for segment in domain.split("_"):
            start, end = map(int, segment.split("-"))
            if not 1 <= start <= end <= len(positions):
                raise ValueError(f"Domain outside parent coordinates: {segment}")
            mapped = [pos for pos in positions[start - 1 : end] if pos is not None]
            if not mapped:
                raise ValueError(f"Domain has no canonical residues: {segment}")
            segments.append(f"{mapped[0]}-{mapped[-1]}")
        domains.append("_".join(segments))
    return ",".join(domains)


def input_identity(config):
    """Hash the candidate TSV and bait JSON to detect changed inputs."""
    return fingerprint(
        dict(
            candidates=config["candidates_tsv"].read_text(),
            baits=config["baits_json"].read_text(),
        )
    )


def apply_references(config, data):
    """Attach reference labels to the specified bait/protein or bait/module pairs."""
    rows = (
        read_tsv(config["reference_pairs_tsv"])
        if config.get("reference_pairs_tsv")
        else []
    )
    for pair in data["pairs"].values():
        pair.reference_label = pair.reference_scope = None
    seen = set()
    for row in rows:
        key = (row["bait_id"], row["uniprot_id"], row.get("module_id", ""))
        if key in seen:
            raise ValueError(f"Duplicate reference evidence: {key}")
        seen.add(key)
        if (
            row["bait_id"] not in data["baits"]
            or row["uniprot_id"] not in data["candidates"]
        ):
            raise ValueError(f"Reference evidence has unknown bait/protein: {key}")
        if row.get("module_id") and (
            row["module_id"] not in data["modules"]
            or data["modules"][row["module_id"]].parent_protein != row["uniprot_id"]
        ):
            raise ValueError(f"Reference evidence has unknown module: {key}")
        for pair in data["pairs"].values():
            module = data["modules"][pair.module_id]
            if (
                pair.bait_id == row["bait_id"]
                and module.parent_protein == row["uniprot_id"]
                and (not row.get("module_id") or pair.module_id == row["module_id"])
            ):
                if pair.reference_scope == "module" and not row.get("module_id"):
                    continue
                pair.reference_label = row["label"]
                pair.reference_scope = "module" if row.get("module_id") else "protein"


def ensure_bait_parent(config, bait):
    """Get the full bait-parent structure used to extract a FINCHES domain surface."""
    import requests

    path = config["work_dir"] / "bait_parents" / f"{bait.uniprot_id}.pdb"
    if not path.is_file():
        response = requests.get(
            f"https://alphafold.ebi.ac.uk/api/prediction/{bait.uniprot_id}", timeout=90
        )
        response.raise_for_status()
        entry = response.json()[0]
        response = requests.get(entry["pdbUrl"], timeout=120)
        response.raise_for_status()
        atomic_text(path, response.text)
    sequence = pdb_sequence(path)
    if sequence[bait.interval[0] - 1 : bait.interval[1]] != bait.sequence:
        raise ValueError(f"FINCHES bait-parent sequence mismatch: {bait.bait_id}")
    return path
