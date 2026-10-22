"""Calculate interface exposure and burial caused when introducing surrounding parent residues."""

from __future__ import annotations

from collections.abc import Sequence

import mdtraj
import numpy

from .process_inputs import AA_TO_LETTER, structure_positions
from .score_models import INITIAL_SETTINGS

PARENT_EXPOSURE_FIELDS = (
    "parent_interface_sasa",
    "parent_context_buried_sasa",
    "parent_context_buried_fraction",
    "parent_interface_exposure_status",
)


def analyze_exposure(data, interfaces, selected_pairs=None, threshold=0.6):
    """Calculate parent and module SASA for recurrent AF-M interface residues."""
    from collections import defaultdict

    from .interface_recurrence import recurrent_residues

    grouped = defaultdict(list)
    for pair in data["pairs"].values():
        if selected_pairs is None or pair.pair_id in selected_pairs:
            grouped[data["modules"][pair.module_id].parent_protein].append(pair)
    output = []
    for accession, pairs in grouped.items():
        candidate = data["candidates"][accession]
        parent, mapping, parent_sasa = None, {}, None
        reason = "missing_parent_structure"
        has_interface = any(
            sum(
                row["model_source"] == "af2_multimer"
                for row in interfaces.get(pair.pair_id, [])
            )
            == len(INITIAL_SETTINGS)
            for pair in pairs
        )
        if (
            has_interface
            and candidate.structure_path
            and candidate.structure_path.exists()
        ):
            try:
                parent, mapping = _parent_coordinates(candidate)
                parent_sasa = mdtraj.shrake_rupley(parent)[0]
            except (OSError, ValueError, KeyError) as error:
                parent = None
                reason = f"unavailable:{error}"
        for pair in pairs:
            selected = [
                row
                for row in interfaces.get(pair.pair_id, [])
                if row["model_source"] == "af2_multimer"
            ]
            result = {field: numpy.nan for field in PARENT_EXPOSURE_FIELDS[:3]}
            result["pair_id"] = pair.pair_id
            result["parent_interface_exposure_status"] = reason
            if not selected:
                result["parent_interface_exposure_status"] = "missing_afm_interfaces"
            elif len(selected) != len(INITIAL_SETTINGS):
                result["parent_interface_exposure_status"] = "incomplete_afm_interfaces"
            elif parent is not None:
                module = data["modules"][pair.module_id]
                construct = data["constructs"][pair.base_construct_id]
                if (
                    candidate.sequence[
                        module.final_interval[0] - 1 : module.final_interval[1]
                    ]
                    != construct.sequence
                ):
                    raise ValueError(
                        f"Canonical module sequence mismatch: {module.module_id}"
                    )
                try:
                    result.update(
                        _module_exposure(
                            parent,
                            parent_sasa,
                            mapping,
                            construct.interval,
                            recurrent_residues(selected, threshold),
                        )
                    )
                except (ValueError, KeyError) as error:
                    result["parent_interface_exposure_status"] = f"unavailable:{error}"
            output.append(result)
    return output


def _parent_coordinates(candidate):
    """Load parent heavy atoms and map their residues to canonical sequence positions."""
    trajectory = mdtraj.load(str(candidate.structure_path))[0]
    indices = []
    for atom in trajectory.topology.chain(0).atoms:
        if not atom.residue.is_protein:
            continue
        if atom.element is None:
            raise ValueError("unknown_parent_atom_element")
        if atom.element.atomic_number > 1:
            indices.append(atom.index)
    if not indices:
        raise ValueError("no_parent_heavy_atoms")
    parent = trajectory.atom_slice(indices)
    residues = list(parent.topology.residues)
    observed = "".join(AA_TO_LETTER.get(residue.name, "X") for residue in residues)
    positions = structure_positions(candidate, observed)
    if not numpy.isfinite(parent.xyz).all():
        raise ValueError("nonfinite_parent_coordinates")
    return parent, {
        position: index
        for index, position in enumerate(positions)
        if position is not None
    }


def _module_exposure(
    parent: mdtraj.Trajectory,
    parent_sasa: numpy.ndarray,
    mapping: dict[int, int],
    interval: tuple[int, int],
    residues: Sequence[int],
) -> dict[str, float | str]:
    """Compare the same interface heavy atoms in parent and isolated module.

    The module uses its modeled inclusive span, including linkers within
    discontinuous Chainsaw calls. Coordinates and default atomic radii stay
    unchanged. MDTraj areas in nm² are converted to Å².

    Args:
        parent: Full parent protein heavy atoms without bait.
        parent_sasa: Per-atom parent SASA in nm².
        mapping: Canonical positions mapped to parent residue indices.
        interval: Exact modeled span in canonical parent coordinates.
        residues: Recurrent AF-M candidate-interface module-relative positions.

    Returns:
        Exposure and context burial in Å², burial fraction and a status.

    Raises:
        ValueError: Interface residues lack a valid parent mapping or SASA.
    """
    start, end = interval
    module_residues = {
        index for position, index in mapping.items() if start <= position <= end
    }
    interface = set()
    for relative in residues:
        if not 1 <= relative <= end - start + 1:
            raise ValueError(f"interface_residue_out_of_range:{relative}")
        position = start + relative - 1
        if position not in mapping:
            raise ValueError(f"missing_parent_interface_residue:{position}")
        interface.add(mapping[position])
    atoms = list(parent.topology.atoms)
    indices = [atom.index for atom in atoms if atom.residue.index in module_residues]
    if not indices:
        raise ValueError("module_absent_from_parent")
    selected = numpy.array([atom.residue.index in interface for atom in atoms])
    exposure = float(parent_sasa[selected].sum(dtype=numpy.float64)) * 100
    isolated = parent.atom_slice(indices)
    isolated_sasa = mdtraj.shrake_rupley(isolated)[0]
    isolated_exposure = (
        float(isolated_sasa[selected[indices]].sum(dtype=numpy.float64)) * 100
    )
    if not numpy.isfinite([exposure, isolated_exposure]).all():
        raise ValueError("nonfinite_interface_sasa")
    buried = isolated_exposure - exposure
    fraction = numpy.nan
    if isolated_exposure > 0:
        fraction = buried / isolated_exposure
    status = "complete"
    if not residues:
        status = "no_recurrent_interface_residues"
    elif isolated_exposure == 0:
        status = "zero_isolated_interface_sasa"
    return dict(
        parent_interface_sasa=exposure,
        parent_context_buried_sasa=buried,
        parent_context_buried_fraction=fraction,
        parent_interface_exposure_status=status,
    )


def analyze_pairs(config, data, interfaces):
    """Calculate missing parent-exposure results and write exposure.tsv."""
    from .records import load_table, write_tsv

    work = config["work_dir"]
    exposure = []
    for row in load_table(work, "exposure.tsv"):
        pair = data["pairs"][row["pair_id"]]
        module = data["modules"][pair.module_id]
        candidate = data["candidates"][module.parent_protein]
        status = row.get("parent_interface_exposure_status")
        ready = (
            status == "missing_parent_structure"
            and candidate.structure_path is not None
            and candidate.structure_path.is_file()
        )
        ready |= status in {"missing_afm_interfaces", "incomplete_afm_interfaces"} and (
            sum(
                item["model_source"] == "af2_multimer"
                for item in interfaces.get(pair.pair_id, [])
            )
            == len(INITIAL_SETTINGS)
        )
        if not ready:
            exposure.append(row)
    available = {row["pair_id"] for row in exposure}
    missing = {
        pair.pair_id for pair in data["pairs"].values() if pair.pair_id not in available
    }
    if missing:
        exposure.extend(
            analyze_exposure(
                data,
                interfaces,
                missing,
                float(config.get("recurrence_threshold", 0.6)),
            )
        )
        write_tsv(work / "exposure.tsv", exposure)
