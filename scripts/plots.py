#!/usr/bin/env python3
"""Figures for the report, drawn from the raw bench logs. Self-contained (no import of summarize.py).

usage: python3 scripts/plots.py results/bench_<id>   ->  report/fig_versions.png, report/fig_sweep.png
"""
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import re


def lines(path, key):
    """Lines 'KEY a=1 b=x ...' of a log, as dicts (same format as scripts/summarize.py reads)."""
    out = []
    for l in Path(path).read_text(errors="ignore").splitlines():
        if l.startswith(key + " "):
            out.append({m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', l)})
    return out

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
# Times New Roman to match the IEEE body text; STIX for math-style labels (Times-compatible).
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman"],
                     "mathtext.fontset": "stix", "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.linewidth": 0.6})

LABELS = {"v0": "v0  baseline: unfused, naive", "v1": r"v1  tiled $QK^{\top}$ and $PV$",
          "v2": "v2  fused, one row per thread", "v3": "v3  2D register micro-tiles",
          "v4": "v4  v3 + 2 blocks per SM", "v5": "v5  v2 + 4 partial sums",
          "v6": r"v6  final (v5 if $d \leq 64$, v3 if $d > 64$)"}
MISSES = {"v3", "v4"}  # slower than the version they started from


def versions_figure(bdir, out):
    per = {}
    for r in (1, 2, 3):
        for t in lines(bdir / "main" / f"round{r}.txt", "TIME"):
            per.setdefault(t["version"], []).append(t)
    order = ["v0", "v1", "v2", "v3", "v4", "v5", "v6"]
    med = {v: statistics.median(float(t["median_ms"]) for t in per[v]) for v in order}
    fig, ax = plt.subplots(figsize=(3.45, 2.35), dpi=240)
    for k, v in enumerate(order):
        y = len(order) - 1 - k
        lo = min(float(t["p25_ms"]) for t in per[v]); hi = max(float(t["p75_ms"]) for t in per[v])
        ax.plot([lo, hi], [y, y], color=TEXT2, lw=0.8, zorder=2)
        miss = v in MISSES
        ax.scatter([med[v]], [y], s=34 if v == "v6" else 26, zorder=3,
                   facecolor="white" if miss else BLUE, edgecolor=GRAY if miss else BLUE, linewidth=1.2)
        note = f"{med[v]:.1f} ms · {med['v0'] / med[v]:.1f}×" + ("  slower than v2" if miss else "")
        ax.text(med[v] * 1.18, y, note, va="center", ha="left", fontsize=7.3,
                color=TEXT2 if miss else TEXT, fontweight="bold" if v == "v6" else "normal")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABELS[v] for v in reversed(order)], fontsize=7.3, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(5, 2600)
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlabel("median time per call, ms (log scale)", fontsize=7.3)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def sweep_figure(bdir, out):
    Ns = [512, 1024, 2048, 4096, 8192]
    data = {}
    for N in Ns:
        for t in lines(bdir / "sweep" / f"N{N}_d64.txt", "TIME"):
            data.setdefault(t["version"], {})[N] = float(t["median_ms"])
    series = [("v0", "v0 baseline", BLUE, "o"), ("v1", "v1 tiled", ORANGE, "s"), ("v6", "v6 final", AQUA, "^")]
    fig, ax = plt.subplots(figsize=(3.45, 2.35), dpi=240)
    for v, name, color, marker in series:
        xs = [N for N in Ns if N in data[v]]
        ys = [data[v][N] for N in xs]
        ax.plot(xs, ys, color=color, lw=1.5, marker=marker, ms=4.2, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3)
        ax.text(xs[-1] * 1.12, ys[-1], f"{name}, {ys[-1]:.0f} ms", va="center", ha="left",
                fontsize=7.2, color=TEXT)
    r = data["v0"][8192] / data["v6"][8192]
    ax.text(23000, 0.3, f"v0 / v6 = {r:.1f}× at $N$ = 8192", ha="right", va="center", fontsize=7.2,
            color=TEXT2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(400, 26000)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel(r"sequence length $N$  ($B = 2$, $H = 8$, $d = 64$)", fontsize=7.3)
    ax.set_ylabel("median time (ms), log scale", fontsize=7.3)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bdir = Path(sys.argv[1])
    Path("report").mkdir(exist_ok=True)
    versions_figure(bdir, "report/fig_versions.png")
    sweep_figure(bdir, "report/fig_sweep.png")
    print("wrote report/fig_versions.png and report/fig_sweep.png")


if __name__ == "__main__":
    main()
