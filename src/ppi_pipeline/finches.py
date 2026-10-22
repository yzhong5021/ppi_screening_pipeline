"""Calculate FINCHES MpipiGG scores for IDR–IDR and IDR–domain pairs."""

from __future__ import annotations

import os
import pathlib
import tempfile
from typing import TYPE_CHECKING

import Bio.PDB
import Bio.SeqUtils

if TYPE_CHECKING:
    from finches.utils.folded_domain_utils import FoldedDomain


def score_pairs(config, data, selected_pairs=None):
    """Calculate sequence epsilon or domain-surface epsilon for each supported module–bait pair."""
    import finches.frontend.mpipi_frontend
    import numpy

    from .process_inputs import ensure_bait_parent, pdb_sequence, structure_positions

    frontend = finches.frontend.mpipi_frontend.Mpipi_frontend()
    pairs = [
        pair
        for pair in data["pairs"].values()
        if (selected_pairs is None or pair.pair_id in selected_pairs)
        and not (config.get("filter_topology") and pair.topology_eligible is False)
        and (
            data["baits"][pair.bait_id].structure_type == "idr"
            or data["modules"][pair.module_id].structure_type == "idr"
        )
    ]
    output = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as temporary:
        temporary = pathlib.Path(temporary) / "surface.pdb"
        folded_baits = {}
        for bait in data["baits"].values():
            if not any(
                pair.bait_id == bait.bait_id
                and data["modules"][pair.module_id].structure_type == "idr"
                for pair in pairs
            ):
                continue
            if bait.structure_type == "domain":
                path = ensure_bait_parent(config, bait)
                folded_baits[bait.bait_id] = surface(
                    path,
                    "A",
                    range(bait.interval[0] - 1, bait.interval[1]),
                    bait.sequence,
                    temporary,
                )
        for pair in pairs:
            module = data["modules"][pair.module_id]
            candidate = data["candidates"][module.parent_protein]
            bait = data["baits"][pair.bait_id]
            construct = data["constructs"][pair.base_construct_id]
            base = dict(
                pair_id=pair.pair_id,
                module_name=module.metadata["module_name"],
                accession=module.parent_protein,
                group=candidate.metadata.get("group", "test"),
                module_type=module.structure_type,
                bait_id=pair.bait_id,
                method="idr_idr_epsilon"
                if bait.structure_type == "idr" and module.structure_type == "idr"
                else "surface_epsilon",
            )
            value = ""
            status = "complete"
            if bait.structure_type == "idr" and module.structure_type == "idr":
                value = float(frontend.epsilon(bait.sequence, construct.sequence))
            elif bait.structure_type == "domain":
                value = float(
                    folded_baits[bait.bait_id].calculate_mean_surface_epsilon(
                        construct.sequence, frontend.IMC_object
                    )
                )
            elif candidate.structure_path and candidate.structure_path.is_file():
                positions = structure_positions(
                    candidate, pdb_sequence(candidate.structure_path)
                )
                indices = [
                    i
                    for i, pos in enumerate(positions)
                    if pos is not None
                    and construct.interval[0] <= pos <= construct.interval[1]
                ]
                expected = "".join(
                    candidate.sequence[positions[i] - 1] for i in indices
                )
                folded = surface(
                    candidate.structure_path, "A", indices, expected, temporary
                )
                value = float(
                    folded.calculate_mean_surface_epsilon(
                        bait.sequence, frontend.IMC_object
                    )
                )
            else:
                status = "missing_structure"
            if value != "" and not numpy.isfinite(value):
                value = ""
                status = "no_surface_score"
            output.append(dict(base, epsilon=value, status=status))
    return output


def surface(
    path: pathlib.Path,
    chain_id: str,
    indices,
    expected: str,
    temporary: pathlib.Path,
) -> FoldedDomain:
    """Extract one interval before calculating its solvent-exposed surface."""
    import finches.utils.folded_domain_utils

    parser = (
        Bio.PDB.MMCIFParser(QUIET=True)
        if path.suffix.lower() == ".cif"
        else Bio.PDB.PDBParser(QUIET=True)
    )
    structure = parser.get_structure("domain", path)
    chain = structure[0][chain_id]
    residues = [residue for residue in chain if residue.id[0] == " "]
    selected = [residues[index] for index in indices]
    sequence = "".join(Bio.SeqUtils.seq1(residue.resname) for residue in selected)
    if sequence != expected:
        raise ValueError(f"FINCHES structure sequence mismatch: {path}")
    keep = {id(residue) for residue in selected}
    for other_chain in list(structure[0]):
        if other_chain.id != chain_id:
            structure[0].detach_child(other_chain.id)
    for residue in list(chain):
        if id(residue) not in keep:
            chain.detach_child(residue.id)
    writer = Bio.PDB.PDBIO()
    writer.set_structure(structure)
    writer.save(str(temporary))
    return finches.utils.folded_domain_utils.FoldedDomain(str(temporary))


def analyze_pairs(config, data):
    """Calculate missing FINCHES scores and write finches.tsv."""
    from .records import load_table, write_tsv

    work = config["work_dir"]
    finches = []
    for row in load_table(work, "finches.tsv"):
        pair = data["pairs"][row["pair_id"]]
        candidate = data["candidates"][data["modules"][pair.module_id].parent_protein]
        ready = (
            row.get("status") == "missing_structure"
            and candidate.structure_path is not None
            and candidate.structure_path.is_file()
        )
        if not ready:
            finches.append(row)
    finches_done = {row["pair_id"] for row in finches}
    finches_missing = {
        pair.pair_id
        for pair in data["pairs"].values()
        if pair.pair_id not in finches_done
        and not (config.get("filter_topology") and pair.topology_eligible is False)
        and (
            data["baits"][pair.bait_id].structure_type == "idr"
            or data["modules"][pair.module_id].structure_type == "idr"
        )
    }
    if config.get("finches", {}).get("enabled", True) and finches_missing:
        write_tsv(
            work / "finches.tsv", finches + score_pairs(config, data, finches_missing)
        )
