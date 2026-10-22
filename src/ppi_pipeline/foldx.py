"""Run FoldX RepairPDB, WT AnalyseComplex and alanine-only Pssm scans."""

from __future__ import annotations

import csv
import logging
import math
import os
import pathlib
import shutil
import subprocess
import tempfile

import Bio.PDB
import Bio.SeqUtils

LOG = logging.getLogger(__name__)


def scan_positions(construct, interfaces, threshold=0.6):
    """Select non-alanine residues; return None until all initial interfaces exist."""
    from .interface_recurrence import recurrent_residues
    from .score_models import INITIAL_SETTINGS

    if sum(row["model_source"] == "af2_multimer" for row in interfaces) != len(
        INITIAL_SETTINGS
    ):
        return None
    return {
        position
        for position in recurrent_residues(interfaces, threshold)
        if construct.sequence[position - 1] != "A"
    }


def scan_status(rows, expected, setting):
    """Check WT, mutation coverage, reference setting and finite interaction energies."""
    if not rows:
        return "not_run"
    wt = [row for row in rows if row["variant_type"] == "wildtype"]
    positions = [
        int(row["residue"]) for row in rows if row["variant_type"] == "alanine"
    ]
    if len(wt) > 1 or len(positions) != len(set(positions)):
        raise ValueError("Duplicate FoldX WT or mutation result")
    for row in rows:
        if row["variant_type"] not in {"wildtype", "alanine"} or (
            setting is not None and row["setting_label"] != setting
        ):
            raise ValueError(f"Stale FoldX reference: {row['pair_id']}")
        if not all(
            math.isfinite(float(row[key]))
            for key in (
                "wt_interaction_energy",
                "mutant_interaction_energy",
                "delta_binding_energy",
            )
        ):
            raise ValueError(f"Nonfinite FoldX energy: {row['pair_id']}")
    return (
        "complete"
        if wt and expected is not None and expected <= set(positions)
        else "incomplete"
    )


def scan_pair(
    binary, pair, data, metrics, interfaces, models, threshold=0.6, positions=None
):
    """Select the highest-actifpTM initial AF-M Model and scan its recurrent interface residues."""
    from .score_models import model_files, reference_model

    model = reference_model(pair, models, metrics)
    construct = data["constructs"][model.construct_id]
    selected = (
        scan_positions(construct, interfaces, threshold)
        if positions is None
        else positions
    )
    if selected is None:
        raise ValueError(f"Missing initial AF-M interfaces: {pair.pair_id}")
    residues = sorted(selected)
    LOG.info(
        "RUN FoldX %s; reference %s, %d mutations",
        pair.pair_id,
        model.setting_label,
        len(residues),
    )
    with model_files(model) as (path, confidence):
        from .score_models import validate_chains

        validate_chains(path, data["baits"][pair.bait_id].sequence, construct.sequence)
        energy, variants = scan(binary, path, residues)
    module = data["modules"][pair.module_id]
    base = dict(
        pair_id=pair.pair_id,
        bait_id=pair.bait_id,
        module_name=module.metadata["module_name"],
        accession=module.parent_protein,
        module_type=module.structure_type,
        setting_label=model.setting_label,
    )
    output = [
        dict(
            base,
            variant_type="wildtype",
            residue="",
            wt_interaction_energy=energy,
            mutant_interaction_energy=energy,
            delta_binding_energy=0,
        )
    ]
    output.extend(dict(base, **variant) for variant in variants)
    return output


def interaction_energy(path: pathlib.Path, pdb: str | None = None) -> float:
    """Read an A/B interaction energy, optionally selecting a Pssm model.

    Args:
        path: Native AnalyseComplex interaction-energy table.
        pdb: Mutant or matched WT filename in a combined Pssm table.

    Returns:
        The selected model's A/B interaction energy.

    Raises:
        ValueError: The table contains no matching A/B interaction.
    """
    with path.open(encoding="utf-8") as file:
        lines = file.readlines()
    for index, line in enumerate(lines):
        fields = [value.strip() for value in line.split("\t")]
        if "Interaction Energy" not in fields:
            continue
        table = csv.DictReader(lines[index + 1 :], fieldnames=fields, delimiter="\t")
        for row in table:
            if {row.get("Group1", "").strip(), row.get("Group2", "").strip()} == {
                "A",
                "B",
            }:
                if (
                    pdb is not None
                    and pathlib.Path(row["Pdb"]).name != pathlib.Path(pdb).name
                ):
                    continue
                return float(row["Interaction Energy"])
    raise ValueError(f"No A/B interaction energy in {path} (PDB={pdb!r})")


def run_command(
    binary: str, directory: pathlib.Path, command: str, pdb: str, *extra: str
) -> None:
    """Run one FoldX operation in its disposable working directory."""
    result = subprocess.run(
        [binary, f"--command={command}", f"--pdb={pdb}", *extra],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    if result.returncode:
        raise RuntimeError(
            f"FoldX {command} failed for {pdb} (exit {result.returncode}):\n{result.stdout[-4000:]}"
        )


def analyze(binary: str, directory: pathlib.Path, pdb: str) -> float:
    """Calculate interaction energy, keeping each output prefix unambiguous."""
    tag = pathlib.Path(pdb).stem
    run_command(
        binary,
        directory,
        "AnalyseComplex",
        pdb,
        "--analyseComplexChains=A,B",
        f"--output-file={tag}",
    )
    paths = list(directory.glob(f"Interaction_{tag}_*.fxout"))
    if len(paths) != 1:
        raise ValueError(f"Expected one interaction output for {pdb}: {paths}")
    return interaction_energy(paths[0])


def matched_models(path: pathlib.Path) -> list[tuple[str, str]]:
    """Read the FoldX PdbList mapping each mutant structure to its matched WT."""
    pairs = []
    names = [word for word in path.read_text().split() if word.endswith(".pdb")]
    if len(names) % 2:
        raise ValueError(f"Unpaired mutant/WT filename in {path}")
    for index in range(0, len(names), 2):
        pair = names[index : index + 2]
        wildtype = [name for name in pair if pathlib.Path(name).name.startswith("WT_")]
        if len(wildtype) != 1:
            raise ValueError(f"Ambiguous matched WT in {path}: {pair}")
        mutant = next(name for name in pair if name != wildtype[0])
        pairs.append((mutant, wildtype[0]))
    return pairs


def scan(
    binary: str, model: pathlib.Path, residues: list[int]
) -> tuple[float, list[dict]]:
    """Repair once, then compare each mutant with its own matched WT."""
    structure = Bio.PDB.PDBParser(QUIET=True).get_structure("complex", model)
    candidate = [residue for residue in structure[0]["B"] if residue.id[0] == " "]
    mutation_positions = []
    positions = []
    for position in residues:
        if not 1 <= position <= len(candidate):
            raise ValueError(f"Candidate residue {position} outside {model}")
        residue = candidate[position - 1]
        amino_acid = Bio.SeqUtils.seq1(residue.resname)
        if amino_acid == "A":
            continue
        if residue.id[2].strip():
            raise ValueError(f"Insertion code at candidate residue {position}")
        mutation_positions.append(f"{amino_acid}B{residue.id[1]}a")
        positions.append(position)
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as temporary:
        directory = pathlib.Path(temporary)
        shutil.copy2(model, directory / "complex.pdb")
        rotabase = pathlib.Path(binary).parent / "rotabase.txt"
        if rotabase.exists():
            (directory / "rotabase.txt").symlink_to(rotabase)
        run_command(binary, directory, "RepairPDB", "complex.pdb")
        repaired = "complex_Repair.pdb"
        energy = analyze(binary, directory, repaired)
        if not mutation_positions:
            return energy, []
        run_command(
            binary,
            directory,
            "Pssm",
            repaired,
            f"--positions={','.join(mutation_positions)}",
            "--aminoacids=A",
            "--analyseComplexChains=A,B",
            "--numberOfRuns=1",
            "--moveNeighbours=true",
        )
        paths = list(directory.glob("PdbList_*.fxout"))
        if len(paths) != 1:
            raise ValueError("FoldX did not produce one mutant/WT PdbList")
        pairs = matched_models(paths[0])
        if len(pairs) != len(positions):
            raise ValueError("FoldX mutant/WT count differs from mutation count")
        energies = list(
            directory.glob(f"Interaction_{pathlib.Path(repaired).stem}_*.fxout")
        )
        if len(energies) != 1:
            raise ValueError("Pssm did not produce one interaction-energy table")
        output = []
        for position, (mutant, wildtype) in zip(positions, pairs):
            wt_energy = interaction_energy(energies[0], wildtype)
            mutant_energy = interaction_energy(energies[0], mutant)
            output.append(
                dict(
                    variant_type="alanine",
                    residue=position,
                    wt_interaction_energy=wt_energy,
                    mutant_interaction_energy=mutant_energy,
                    delta_binding_energy=mutant_energy - wt_energy,
                )
            )
        return energy, output


def analyze_pairs(config, data, models, metrics, interfaces):
    """Run pending FoldX analyses for passing pairs and write foldx.tsv after each batch."""
    from concurrent.futures import ThreadPoolExecutor

    from .records import load_table, write_tsv
    from .score_models import reference_model

    work = config["work_dir"]

    completed = load_table(work, "foldx.tsv")
    from collections import defaultdict

    done = defaultdict(list)
    for row in completed:
        done[row["pair_id"]].append(row)
    pending = []
    for pair in data["pairs"].values():
        if pair.actifptm_pass is not True:
            continue
        construct = data["constructs"][pair.base_construct_id]
        expected = scan_positions(
            construct,
            interfaces[pair.pair_id],
            float(config.get("recurrence_threshold", 0.6)),
        )
        if expected is None:
            raise ValueError(f"Missing initial AF-M interfaces: {pair.pair_id}")
        existing = done[pair.pair_id]
        setting = reference_model(pair, models, metrics).setting_label
        if scan_status(existing, expected, setting) == "complete":
            continue
        if existing:
            wt = [row for row in existing if row["variant_type"] == "wildtype"]
            positions = {
                int(row["residue"])
                for row in existing
                if row["variant_type"] == "alanine"
            }
            missing = expected - positions
            pending.append((pair, sorted(missing), bool(wt)))
        else:
            pending.append((pair, sorted(expected), False))
    if pending:
        import shutil

        binary = shutil.which(config["foldx"]["binary"])
        if binary is None:
            raise FileNotFoundError("Registered FoldX executable missing")
        workers = int(config["runtime"].get("threads", 1))
        pending.sort(
            key=lambda item: len(
                data["constructs"][item[0].base_construct_id].sequence
            ),
            reverse=True,
        )
        # Save each completed batch of WT and alanine-scan results.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(pending), workers):
                batch = pending[start : start + workers]
                futures = [
                    executor.submit(
                        scan_pair,
                        binary,
                        pair,
                        data,
                        metrics,
                        interfaces[pair.pair_id],
                        models,
                        float(config.get("recurrence_threshold", 0.6)),
                        positions,
                    )
                    for pair, positions, has_wt in batch
                ]
                for future, (pair, _, has_wt) in zip(futures, batch):
                    error = future.exception()
                    if error is None:
                        completed.extend(
                            row
                            for row in future.result()
                            if not has_wt or row["variant_type"] != "wildtype"
                        )
                    else:
                        LOG.error("FAIL FoldX %s: %s", pair.pair_id, error)
                write_tsv(work / "foldx.tsv", completed)
                for future in futures:
                    future.result()
