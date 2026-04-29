"""
Stage 5 – visualise.py
────────────────────────
Produces all figures required by the lab:

    1. kde_intra_inter_{level}.png  — KDE of intra vs inter distances per level
    2. kde_all_levels.png           — intra KDE overlaid across all precision levels
    3. intra_inter_comparison.png   — bar chart: mean intra/inter per level with std
    4. ratio_evolution.png          — intra/inter ratio across precision levels
    5. file_size_vs_precision.png   — disk space per format
    6. compute_time_vs_precision.png — distance computation time per format

Usage (called by DVC):
    python src/visualise.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe on all platforms
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import gaussian_kde

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── style ─────────────────────────────────────────────────────────────────────

LEVELS      = ["float64", "float32", "float16", "int8"]
LEVEL_LABELS = {"float64": "float64\n(reference)", "float32": "float32",
                "float16": "float16", "int8": "int8"}
COLORS      = {"float64": "#2c3e50", "float32": "#2980b9",
               "float16": "#27ae60", "int8":    "#e67e22"}
INTRA_COLOR = "#c0392b"
INTER_COLOR = "#2980b9"

plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linestyle":   "--",
    "figure.dpi":       150,
})


# ── helpers ───────────────────────────────────────────────────────────────────

def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_distances(dist_dir: Path, level: str):
    data = np.load(dist_dir / f"distances_{level}.npz", allow_pickle=True)
    return data["intra_distances"], data["inter_distances"]


def kde_curve(data: np.ndarray, bw: float, n_points=500):
    """Return (x, y) for a KDE curve over data."""
    kde  = gaussian_kde(data, bw_method=bw)
    xmin = max(0, data.min() - 0.02)
    xmax = min(1, data.max() + 0.02)
    x    = np.linspace(xmin, xmax, n_points)
    return x, kde(x)


# ── figure 1: per-level KDE (intra vs inter) ─────────────────────────────────

def plot_kde_per_level(dist_dir, fig_dir, bw):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=False)
    axes = axes.flatten()

    for ax, level in zip(axes, LEVELS):
        intra, inter = load_distances(dist_dir, level)

        xi, yi = kde_curve(intra, bw)
        xe, ye = kde_curve(inter, bw)

        ax.fill_between(xi, yi, alpha=0.25, color=INTRA_COLOR)
        ax.fill_between(xe, ye, alpha=0.25, color=INTER_COLOR)
        ax.plot(xi, yi, color=INTRA_COLOR, lw=2,
                label=f"Intra-speaker (μ={intra.mean():.4f})")
        ax.plot(xe, ye, color=INTER_COLOR, lw=2,
                label=f"Inter-speaker (μ={inter.mean():.4f})")

        ax.axvline(intra.mean(), color=INTRA_COLOR, lw=1.2, ls="--", alpha=0.8)
        ax.axvline(inter.mean(), color=INTER_COLOR, lw=1.2, ls="--", alpha=0.8)

        ax.set_title(LEVEL_LABELS[level], fontsize=12, fontweight="bold")
        ax.set_xlabel("Cosine distance")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

    fig.suptitle(
        "Distribution of intra- vs inter-speaker cosine distances\nby precision level",
        fontsize=13, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    out = fig_dir / "kde_intra_inter_by_level.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out.name}")


# ── figure 2: intra KDE overlaid across levels ───────────────────────────────

def plot_kde_overlay(dist_dir, fig_dir, bw):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, pair_type in zip(axes, ("intra", "inter")):
        for level in LEVELS:
            intra, inter = load_distances(dist_dir, level)
            data = intra if pair_type == "intra" else inter
            x, y = kde_curve(data, bw)
            ax.plot(x, y, lw=2, color=COLORS[level],
                    label=f"{level}  (μ={data.mean():.6f})")
            ax.fill_between(x, y, alpha=0.07, color=COLORS[level])

        title = "Intra-speaker distances" if pair_type == "intra" else "Inter-speaker distances"
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Cosine distance")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

    fig.suptitle(
        "Effect of precision reduction on distance distributions",
        fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    out = fig_dir / "kde_overlay_all_levels.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out.name}")


# ── figure 3: mean intra/inter bar chart ─────────────────────────────────────

def plot_mean_distances(dist_dir, fig_dir):
    intra_means, inter_means = [], []
    intra_stds,  inter_stds  = [], []

    for level in LEVELS:
        intra, inter = load_distances(dist_dir, level)
        intra_means.append(intra.mean())
        inter_means.append(inter.mean())
        intra_stds.append(intra.std())
        inter_stds.append(inter.std())

    x     = np.arange(len(LEVELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, intra_means, width, yerr=intra_stds,
                   color=INTRA_COLOR, alpha=0.8, capsize=4,
                   label="Intra-speaker")
    bars2 = ax.bar(x + width/2, inter_means, width, yerr=inter_stds,
                   color=INTER_COLOR, alpha=0.8, capsize=4,
                   label="Inter-speaker")

    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.set_ylabel("Mean cosine distance")
    ax.set_title("Mean intra- and inter-speaker distances by precision level",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.4f"))

    # Annotate bars with exact values
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(f"{h:.4f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    out = fig_dir / "intra_inter_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out.name}")


# ── figure 4: ratio evolution ─────────────────────────────────────────────────

def plot_ratio_evolution(dist_dir, fig_dir):
    ratios = []
    for level in LEVELS:
        intra, inter = load_distances(dist_dir, level)
        ratios.append(intra.mean() / inter.mean())

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(LEVELS, ratios, "o-", color="#8e44ad", lw=2.5, ms=8, zorder=3)
    for i, (lvl, r) in enumerate(zip(LEVELS, ratios)):
        ax.annotate(f"{r:.6f}", (i, r),
                    xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9)

    ax.axhline(1.0, color="grey", lw=1, ls="--", alpha=0.6,
               label="ratio = 1 (intra = inter)")
    ax.set_ylabel("Intra / inter mean distance ratio")
    ax.set_title("Intra/inter ratio across precision levels",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(ratios) * 1.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out = fig_dir / "ratio_evolution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out.name}")


# ── figure 5 & 6: computational impact ───────────────────────────────────────

def plot_computational_impact(prec_report_path, dist_report_path, fig_dir):
    with open(prec_report_path) as f:
        prec = json.load(f)
    with open(dist_report_path) as f:
        dist = json.load(f)

    sizes = [prec[l]["file_size_mb"]      for l in LEVELS]
    times = [dist[l]["computation_time_s"] for l in LEVELS]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # File sizes
    ax = axes[0]
    bars = ax.bar(LEVELS, sizes,
                  color=[COLORS[l] for l in LEVELS], alpha=0.85)
    ax.set_ylabel("File size (MB)")
    ax.set_title("Disk space per precision format", fontweight="bold")
    for bar, s in zip(bars, sizes):
        ax.annotate(f"{s:.2f} MB",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9)

    # Compute times
    ax = axes[1]
    bars = ax.bar(LEVELS, times,
                  color=[COLORS[l] for l in LEVELS], alpha=0.85)
    ax.set_ylabel("Time (s)")
    ax.set_title("Distance matrix computation time", fontweight="bold")
    for bar, t in zip(bars, times):
        ax.annotate(f"{t:.3f}s",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9)

    fig.suptitle("Computational impact of precision reduction",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "computational_impact.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved {out.name}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    params   = load_params()
    dist_dir = Path(params["distances"]["output_dir"])
    fig_dir  = Path(params["visualisation"]["output_dir"])
    bw       = params["visualisation"]["kde_bw"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    prec_report = Path(params["precision"]["output_dir"]) / "precision_report.json"
    dist_report = dist_dir / "distances_report.json"

    log.info("Generating figures …")
    plot_kde_per_level(dist_dir, fig_dir, bw)
    plot_kde_overlay(dist_dir, fig_dir, bw)
    plot_mean_distances(dist_dir, fig_dir)
    plot_ratio_evolution(dist_dir, fig_dir)
    plot_computational_impact(prec_report, dist_report, fig_dir)

    log.info(f"All figures saved to {fig_dir}/")


if __name__ == "__main__":
    main()
