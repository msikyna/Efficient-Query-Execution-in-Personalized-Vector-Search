"""Compare allocation of 16 projections between small and large eigenvalues.

Use the main report's 80-query cohort and eight-thread corpus runs. The
figure compares fixed-cost projection counts, not independent changes in s
or h. Source experiment data and the analysis report are left unchanged.
"""

import ast
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/spectral_interval_filtering/analysis/full_datasets_all_k_spectral.csv"
OUTPUT = ROOT / "output/pdf/spectral_eigendirection_allocation"
KEY = ["dataset", "dataset_size", "query", "C", "k"]
FIELDS = ["candidates", "original_refined", "spectral_full_refinements",
          "spectral_bound_accepted", "spectral_bound_rejected",
          "original_filter_and_refine_time", "spectral_filter_and_refine_time"]
CORPORA = [
    ("Profimedia", 20_000_000, "Profimedia 20M", "#0072B2", "o"),
    ("LAION", 100_000_000, "LAION 100M", "#D55E00", "s"),
    ("LAION", 200_000_000, "LAION 200M", "#009E73", "^"),
    ("LAION", 400_000_000, "LAION 400M", "#AA4499", "D"),
]


def summarize():
    data = pd.read_csv(SOURCE, usecols=KEY + ["spectral_bounds"] + FIELDS)
    pairs = data.spectral_bounds.map(ast.literal_eval)
    data["s"] = pairs.map(lambda pair: pair[0])
    data["h"] = pairs.map(lambda pair: pair[1])
    assert len(data) == 64_000 and data["query"].nunique() == 80
    assert not data.duplicated(KEY + ["s", "h"]).any()
    data = data.loc[data.s + data.h == 16].copy()
    assert len(data) == 32_000
    assert set(zip(data.s, data.h)) == {(0, 16), (4, 12), (8, 8), (12, 4), (16, 0)}
    assert data.groupby(KEY).size().eq(5).all()
    for field in ("candidates", "original_refined", "original_filter_and_refine_time"):
        assert data.groupby(KEY)[field].nunique().eq(1).all()
    assert (data.spectral_bound_accepted + data.spectral_bound_rejected
            + data.spectral_full_refinements).eq(data.candidates).all()

    groups = ["dataset", "dataset_size", "s", "h"]
    summary = data.groupby(groups)[FIELDS].mean().reset_index()
    summary["searches"] = data.groupby(groups).size().to_numpy()
    assert summary.searches.eq(1600).all()
    # Ratios of means equal ratios of sums here because groups have the same
    # search count. These are not means of per-search percentages or ratios.
    summary["candidate_occurrences_fully_scored_pct"] = (
        100 * summary.spectral_full_refinements / summary.candidates)
    summary["refinement_time_pct_of_direct"] = (
        100 * summary.spectral_filter_and_refine_time
        / summary.original_filter_and_refine_time)
    pooled = data.groupby(["s", "h"])[FIELDS].mean().reset_index()

    one_sided = data.loc[data.s.isin([0, 16])]
    work = one_sided.pivot(index=KEY, columns="s", values="spectral_full_refinements")
    time = one_sided.pivot(index=KEY, columns="s", values="spectral_filter_and_refine_time")
    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "queries": 80, "matrices": 400, "searches_per_setting": 6400,
        "projection_count": 16,
        "candidate_fraction": "100 * sum(J) / sum(candidates) within each corpus and setting",
        "time_fraction": "100 * mean(spectral refinement time) / mean(direct refinement time)",
        "paired_searches_with_fewer_full_scores_at_16_0_than_0_16": int((work[16] < work[0]).sum()),
        "paired_searches_faster_at_16_0_than_0_16": int((time[16] < time[0]).sum()),
        "interpretation": "Fixed projection budget. Increasing s decreases h. Single recorded execution per search and setting.",
    }
    return summary, pooled, manifest


def plot(summary):
    mpl.rcParams.update({"font.family": "serif", "font.size": 8,
                         "mathtext.fontset": "stix", "axes.linewidth": .65,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.85), sharex=True)
    fields = ["candidate_occurrences_fully_scored_pct", "refinement_time_pct_of_direct"]
    for dataset, size, label, color, marker in CORPORA:
        rows = summary.loc[summary.dataset.eq(dataset) & summary.dataset_size.eq(size)].sort_values("s")
        for ax, field in zip(axes, fields):
            ax.plot(rows.s, rows[field], label=label, color=color, marker=marker,
                    lw=1.1, ms=4.1, markeredgecolor="white", markeredgewidth=.45,
                    clip_on=False, zorder=3)
    for ax in axes:
        ax.set_xlim(-.7, 16.7)
        ax.set_ylim(-3, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dedede", lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=.6, labelsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_title("(a) Full Mahalanobis evaluations", loc="left", fontsize=8.5, pad=5)
    axes[1].set_title("(b) Refinement time", loc="left", fontsize=8.5, pad=5)
    axes[0].set_ylabel("Candidates fully\nscored (%)", fontsize=8)
    axes[1].set_ylabel("Refinement time\n(% of direct)", fontsize=8)
    axes[1].axhline(100, color="#777777", ls=(0, (3, 3)), lw=.7, zorder=1)
    axes[1].set_xticks([0, 4, 8, 12, 16],
                       ["(0,16)", "(4,12)", "(8,8)", "(12,4)", "(16,0)"])
    axes[1].set_xlabel(r"Spectral setting $(s,h)$, with $s+h=16$", fontsize=8, labelpad=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.55, .995),
               ncol=2, frameon=False, fontsize=7.5, columnspacing=1.2,
               handletextpad=.5, handlelength=1.7)
    fig.subplots_adjust(left=.19, right=.98, bottom=.13, top=.82, hspace=.48)
    return fig


def main():
    summary, pooled, manifest = summarize()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    pooled.to_csv(OUTPUT.with_name(OUTPUT.name + "_pooled.csv"), index=False)
    OUTPUT.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    fig = plot(summary)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(json.dumps(manifest, indent=2))
    print(OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
