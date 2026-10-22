"""Plot top modules, maximum actifpTM, per-candidate module scores and positive controls."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.backends.backend_pdf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_METRICS = (
    ("median_actifptm", "median actifpTM", "#d62728"),
    ("ipSAE", "median ipSAE", "#1f77b4"),
    ("pDockQ2", "pdockQ2", "#2ca02c"),
    ("iPTM", "median iPTM", "#9467bd"),
)


def _metric_points(axis, table):
    for column, label, color in _METRICS:
        axis.scatter(
            np.arange(len(table)),
            pd.to_numeric(table[column], errors="coerce"),
            label=label,
            color=color,
            s=28,
        )
    axis.set(ylabel="Score", ylim=(0, 1.02))
    axis.grid(alpha=0.15)
    axis.spines[["top", "right"]].set_visible(False)


def score_plot(table, title):
    table = table.sort_values(
        ["median_actifptm", "iPTM"], ascending=False, kind="stable"
    ).head(10)
    figure, axis = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    _metric_points(axis, table)
    axis.set_xticks(
        np.arange(len(table)),
        (table.module_name + " / " + table.bait_id).tolist(),
        rotation=45,
        ha="right",
        fontsize=8,
    )
    axis.set_title(title)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False)
    return figure


def _maximum_scores(modules, cutoff):
    figure, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    for index, (bait, kind, label) in enumerate(_pair_classes(modules)):
        values = modules.loc[
            (modules.bait_id == bait) & (modules.type == kind), "max_actifptm"
        ].dropna()
        axis.hist(
            values,
            bins=np.linspace(0, 1, 26),
            histtype="step",
            linewidth=1.5,
            color=f"C{index}",
            label=f"{label} ({int((values > cutoff).sum())}/{len(values)} > {cutoff:g})",
        )
    axis.axvline(cutoff, color="black", linestyle=":")
    axis.set(
        xlabel="Max AF-M actifpTM (3 seeds)",
        ylabel="Modules",
        xlim=(0, 1),
        title="Maximum actifpTM, all modules",
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    return figure


def _module_scores(accession, modules, cutoff):
    figure, axis = plt.subplots(figsize=(13, 4.8), layout="constrained")
    for index, (bait, kind, label) in enumerate(_pair_classes(modules)):
        rows = modules[(modules.bait_id == bait) & (modules.type == kind)]
        if rows.empty:
            continue
        points = axis.scatter(
            (rows.start + rows.end) / 2,
            rows.max_actifptm,
            s=20,
            alpha=0.65,
            label=label,
            color=f"C{index}",
        )
        axis.hlines(
            rows.max_actifptm,
            rows.start,
            rows.end,
            color=points.get_facecolor()[0],
            alpha=0.2,
        )
    gene = modules.gene_name.dropna()
    gene = str(gene.iloc[0]) if not gene.empty else accession
    protein = modules.protein_name.dropna()
    protein = str(protein.iloc[0]) if not protein.empty else gene
    axis.axhline(cutoff, color="black", linestyle=":")
    axis.set(
        xlabel="Full-protein residue (1-based)",
        ylabel="Max AF-M actifpTM",
        ylim=(0, 1.03),
        title=f"{protein} ({gene}/{accession}): Module scores",
    )
    axis.set_xlim(left=0)
    axis.grid(axis="y", alpha=0.15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False)
    return figure


def _positive_controls(controls):
    proteins = list(controls.groupby("accession"))
    baits = list(dict.fromkeys(controls.bait_id))
    labels = {"ctd": "CTD", "tail": "Tail"}
    figure, axes = plt.subplots(
        len(proteins),
        len(baits),
        figsize=(7.5 * len(baits), 3.8 * len(proteins)),
        squeeze=False,
    )
    for row, (accession, modules) in enumerate(proteins):
        gene = modules.gene_name.dropna()
        gene = str(gene.iloc[0]) if not gene.empty else accession
        for column, bait in enumerate(baits):
            label = labels.get(bait, bait)
            selected = modules[modules.bait_id == bait].sort_values(
                ["median_actifptm", "iPTM"], ascending=False, kind="stable"
            )
            axis = axes[row, column]
            _metric_points(axis, selected)
            axis.set_xticks(
                np.arange(len(selected)),
                selected.module_name.tolist(),
                rotation=55,
                ha="right",
                fontsize=7,
            )
            axis.set_title(f"{gene}/{accession}, {label}")
    figure.suptitle("Positive controls")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.97))
    return figure


def make_figures(results: Path, cutoff=0.3):
    """Read module_score_table.tsv and write all_results.pdf and the summary plots."""
    modules = pd.read_csv(results / "module_score_table.tsv", sep="\t")
    candidates = modules[modules.group == "test"]
    directory = results / "summary"
    directory.mkdir(exist_ok=True)
    selections = [("top10_overall", "Top-10 modules, overall", candidates)]
    for bait, kind, label in _pair_classes(modules):
        selected = candidates[(candidates.bait_id == bait) & (candidates.type == kind)]
        selections.append((f"top10_{bait}_{kind}", f"Top-10 {label} modules", selected))
    temporary = results / ".all_results.pdf.tmp"
    with matplotlib.backends.backend_pdf.PdfPages(temporary) as report:
        for name, title, selected in selections:
            figure = score_plot(selected, title)
            figure.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
            report.savefig(figure, bbox_inches="tight")
            plt.close(figure)
        figure = _maximum_scores(modules, cutoff)
        figure.savefig(directory / "maximum_actifptm_all_modules.png", dpi=200)
        report.savefig(figure)
        plt.close(figure)
        for accession, group in modules.groupby("accession"):
            figure = _module_scores(accession, group, cutoff)
            report.savefig(figure)
            plt.close(figure)
    temporary.replace(results / "all_results.pdf")
    controls = modules[modules.group == "positive"]
    if not controls.empty:
        figure = _positive_controls(controls)
        figure.savefig(directory / "positive_controls.png", dpi=200)
        figure.savefig(directory / "positive_controls.pdf")
        plt.close(figure)


def _pair_classes(modules):
    """Keep input bait order and domain/IDR order, including additional bait IDs."""
    labels = {"ctd": "CTD", "tail": "Tail"}
    return [
        (
            bait,
            kind,
            f"{labels.get(bait, bait)}-{'domain' if kind == 'domain' else 'IDR'}",
        )
        for bait in dict.fromkeys(modules.bait_id)
        for kind in ("domain", "idr")
    ]
