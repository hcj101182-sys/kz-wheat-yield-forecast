#!/usr/bin/env python3
"""
Redraw the paper figures at IEEE single-column width (3.5 in), as vector PDF (plus PNG previews).

Reads the results already produced by model/kz_snow_model.py and model/usda_benchmark.py,
so no model is re-run. Run from the project root:
    python figures/make_figures.py
Outputs: figures/fig_skill.pdf, fig_mechanism.pdf (+ .png previews)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from kz_snow_model import STUDY_OBLASTS, SNOW, SOIL, full_sample_anomalies, load_data  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
W = 3.5                                   # IEEE column width, inches

# palette (validated categorical order) and text/structure tokens; white surface for print
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#3d3c39", "#6b6a66", "#e1e0d9", "#a9a89d", "#ffffff"
SHORT = {"Akmolinskaya": "Akmola", "Kustanayskaya": "Kostanay", "Severo-kazachstanskaya": "North Kazakhstan"}
CUTOFFS = ["Apr", "May", "Jun", "Jul", "Aug"]
MODEL = "Mean"                            # pre-specified: mean of ridge, RF and GBM
FEATURES = os.path.join(ROOT, "data", "gee_export", "kz_oblast_features_v2_2001_2025.csv")


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,   # embedded TrueType fonts
    })
    return plt


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)


def fig_skill(plt):
    skill = pd.read_csv(os.path.join(RES, "skill_loyo.csv"))
    series = ["Base", "Base+Snow", "Base+Soil", "Base+Snow+Soil"]
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    x = np.arange(len(CUTOFFS))
    offsets = np.linspace(-0.15, 0.15, len(series))
    ax.axhline(0, color=AXIS, linewidth=0.8)
    for fs, col, mk, dx in zip(series, C, markers, offsets):
        s = skill.query("model==@MODEL and feature_set==@fs").set_index("cutoff").reindex(CUTOFFS)
        ax.vlines(x + dx, s["msess_lo"], s["msess_hi"], color=col, linewidth=0.8, alpha=0.55)
        ax.plot(x + dx, s["msess"], color=col, linewidth=1.3, marker=mk, markersize=3.6,
                markeredgecolor=SURFACE, markeredgewidth=0.6, label=fs)
    ax.text(len(CUTOFFS) - 0.55, -0.015, "trend-only baseline", color=MUTED, fontsize=5.5, ha="right", va="top")
    ax.set_xticks(x, [f"end of {c}" for c in CUTOFFS])
    ax.set_xlim(-0.5, len(CUTOFFS) - 0.5)
    lo = np.nanmin(skill.query("model==@MODEL and feature_set in @series")["msess_lo"])
    hi = np.nanmax(skill.query("model==@MODEL and feature_set in @series")["msess_hi"])
    ax.set_ylim(min(-0.2, lo - 0.05), hi + 0.05)
    ax.set_ylabel("MSESS vs. trend")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6, columnspacing=1.0,
              borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_skill")
    plt.close(fig)


def fig_mechanism(plt):
    df = load_data(FEATURES, os.path.join(ROOT, "data", "kz_wheat_yield_oblast.csv"), STUDY_OBLASTS)
    z = full_sample_anomalies(df, [c for c in SNOW + SOIL if c in df.columns])
    sm = pd.read_csv(os.path.join(ROOT, "data", "gee_export", "kz_oblast_smap_2015_2025.csv")).rename(columns={"ADM1_NAME": "oblast"})
    sm["smap_z"] = sm.groupby("oblast")["smap_root_apr"].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    zs = z.merge(sm[["oblast", "year", "smap_z"]], on=["oblast", "year"])
    # peak SWE re-standardized within 2015-2025 so both axes of panel (c) use the same years
    zs["swe_z"] = zs.groupby("oblast")["swe_max_mm"].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75))
    panels = [(z, "swe_max_mm", "anom", "Yield anomaly (t/ha)", "(a)"),
              (z, "swe_max_mm", "sm3_apr", "Apr. soil moisture (z)", "(b) ERA5-Land, 28–100 cm"),
              (zs, "swe_z", "smap_z", "", "(c) SMAP root zone")]
    for ax, (d, xc, yc, yl, tag) in zip(axes, panels):
        for o, col in zip(STUDY_OBLASTS, C):
            g = d[d["oblast"] == o]
            ax.scatter(g[xc], g[yc], s=6, color=col, edgecolor=SURFACE, linewidth=0.3, label=SHORT[o])
        b1, b0 = np.polyfit(d[xc], d[yc], 1)
        xs = np.linspace(d[xc].min(), d[xc].max(), 50)
        ax.plot(xs, b1 * xs + b0, color=INK2, linewidth=0.8)
        r = np.corrcoef(d[xc], d[yc])[0, 1]
        ax.set_title(tag, loc="left", fontsize=5.8, color=INK, pad=2)
        ax.text(0.97, 0.03, f"r = {r:.2f}", transform=ax.transAxes, va="bottom", ha="right", fontsize=5.8, color=INK)
        ax.set_xlabel("Peak SWE (z)", fontsize=6)
        ax.set_ylabel(yl, fontsize=6)
        ax.tick_params(labelsize=5.5)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.25, rect=(0, 0.09, 1, 1), w_pad=0.5)
    fig.legend(h, l, loc="lower center", ncol=3, handletextpad=0.2, columnspacing=1.2, markerscale=1.4, fontsize=6)
    save(fig, "fig_mechanism")
    plt.close(fig)


if __name__ == "__main__":
    plt = setup()
    fig_skill(plt)
    fig_mechanism(plt)
    print("written to", OUT)
