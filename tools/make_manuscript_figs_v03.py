# -*- coding: utf-8 -*-
"""v0.3 (B1) manuscript figures: Fig. 1 and Fig. 4 (reads results_v03 for the extended FMNIST runs).
Original (2026-12-27) script kept.

Draws the camera-ready versions of Fig. 1 and Fig. 4 directly from
results/*/history.csv, so that every curve can be traced to a raw log.

  Fig. 1  fig1_rounds_vs_wallclock.{png,pdf}
          FashionMNIST, five strategies (A3, n=5, 400 rounds).
          (a) a=0.1 acc vs rounds    (b) a=0.1 acc vs simulated wall-clock
          (c) a=0.5 acc vs rounds    (d) a=0.5 acc vs simulated wall-clock
  Fig. 4  fig4_deadline_vs_oort_wallclock.{png,pdf}
          Six strategies incl. Oort-style selection (adapted), clean protocol P1, n=5.
          (a) CIFAR-10 a=0.1  (b) CIFAR-10 a=0.5  (c) FashionMNIST a=0.1  (d) FashionMNIST a=0.5
          acc vs simulated wall-clock (step convention).

Conventions (identical to tools/analyze_a3.py):
  * acc vs rounds: mean +/- 1 sd over seeds at each logged round.
  * acc vs wall-clock: grid of 10 s; for each seed the value at T is the
    test accuracy of the last logged round with wall_time_s <= T
    (step convention, no interpolation); mean +/- 1 sd over seeds.
    A strategy's curve is drawn only up to the smallest final wall-clock
    time among its seeds (no extrapolated plateau).
Only seeds 0-4 and the clean protocol P1 runs (cifar_e1_*, cifar_e3_oort_*,
a3_fmnist_*, oort_fmnist_*) are read.  Old F5 runs (cifar_v2_*) are never touched.
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [0, 1, 2, 3, 4]
ALPHAS = ["0.1", "0.5"]
STRATS5 = ["fedavg", "fedprox", "stc", "poc", "deadline"]
STRATS6 = STRATS5 + ["oort"]
LABEL = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "stc": "STC (top-$k$ + EF)",
    "poc": "PoC",
    "deadline": "DeadlineFed",
    "oort": "Oort-style (adapted)",
}
COLOR = {
    "fedavg": "#1f77b4",
    "fedprox": "#ff7f0e",
    "stc": "#2ca02c",
    "poc": "#d62728",
    "deadline": "#6a3d9a",
    "oort": "#8c564b",
}
LW = {"deadline": 2.2}
DEFAULT_LW = 1.6


def run_dir(results, dataset, strat, alpha, seed):
    if dataset == "fmnist":
        if strat == "oort":
            return os.path.join(results, f"oort_fmnist_a{alpha}_s{seed}")
        return os.path.join(results, f"a3_fmnist_{strat}_a{alpha}_s{seed}")
    if dataset == "cifar":
        if strat == "oort":
            return os.path.join(results, f"cifar_e3_oort_a{alpha}_s{seed}")
        return os.path.join(results, f"cifar_e1_{strat}_a{alpha}_s{seed}")
    raise ValueError(dataset)


def read_history(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc", "") == "":
                continue
            rows.append({
                "round": int(r["round"]),
                "wall": float(r["wall_time_s"]),
                "acc": float(r["test_acc"]),
            })
    return rows


def run_dir_v03(results, dataset, strat, alpha, seed):
    """v0.3 after B1: FMNIST DeadlineFed -> results_v03\\v03_a3_fmnist_deadline_a{a}_s{sd}_r900;
    FMNIST Oort-style alpha=0.1 seed 1 -> results_v03\\v03_oort_fmnist_a0.1_s1_r480; else results\\."""
    r3 = os.path.join(os.path.dirname(os.path.abspath(results)), "results_v03")
    if dataset == "fmnist" and strat == "deadline":
        return os.path.join(r3, f"v03_a3_fmnist_deadline_a{alpha}_s{seed}_r900")
    if dataset == "fmnist" and strat == "oort" and alpha == "0.1" and seed == 1:
        return os.path.join(r3, "v03_oort_fmnist_a0.1_s1_r480")
    return run_dir(results, dataset, strat, alpha, seed)


def load(results, dataset, strat, alpha):
    out = {}
    for sd in SEEDS:
        p = os.path.join(run_dir_v03(results, dataset, strat, alpha, sd), "history.csv")
        out[sd] = read_history(p)
    return out


def curve_rounds(runs, rmax=400):
    """mean/sd accuracy at every logged round (all seeds share the round grid); capped at rmax."""
    arr = np.array([[r["acc"] for r in runs[sd] if r["round"] <= rmax] for sd in SEEDS])
    rs = np.array([r["round"] for r in runs[SEEDS[0]] if r["round"] <= rmax])
    return rs, arr.mean(0), arr.std(0, ddof=1)


def curve_wall(runs, tmax, step=10.0):
    """step-convention accuracy on a time grid, truncated at the min final wall."""
    grid = np.arange(0.0, tmax + 1e-9, step)
    end_min = min(runs[sd][-1]["wall"] for sd in SEEDS)
    curves = []
    for sd in SEEDS:
        w = np.array([r["wall"] for r in runs[sd]])
        ac = np.array([r["acc"] for r in runs[sd]])
        idx = np.clip(np.searchsorted(w, grid, side="right") - 1, 0, len(ac) - 1)
        curves.append(ac[idx])
    curves = np.array(curves)
    mask = grid <= end_min + 1e-9
    return grid[mask], curves.mean(0)[mask], curves.std(0, ddof=1)[mask], end_min


def style_axis(ax, xlabel, ylabel, letter):
    ax.grid(alpha=0.28, lw=0.6)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes, fontsize=12, fontweight="bold")


def make_fig1(results, outdir, dpi=300):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4))
    handles, labels = None, None
    for row, alpha in enumerate(ALPHAS):
        # ---- acc vs rounds ----
        ax = axes[row][0]
        for s in STRATS5:
            runs = load(results, "fmnist", s, alpha)
            rs, m, sd_ = curve_rounds(runs)
            ax.plot(rs, m, label=LABEL[s], color=COLOR[s], lw=LW.get(s, DEFAULT_LW))
            ax.fill_between(rs, m - sd_, m + sd_, color=COLOR[s], alpha=0.12, lw=0)
        ax.axvline(100, ls="--", color="0.45", lw=1.0)
        ax.text(104, 0.115, "round budget $R=100$", fontsize=8.5, color="0.35")
        ax.set_xlim(0, 400)
        ax.set_ylim(0.05, 0.90)
        style_axis(ax, "Communication rounds", "Test accuracy", "ac"[row])
        ax.set_title(rf"FashionMNIST, $\alpha={alpha}$: rounds", fontsize=10.5)
        if row == 0:
            handles, labels = ax.get_legend_handles_labels()
        # ---- acc vs wall-clock ----
        ax = axes[row][1]
        for s in STRATS5:
            runs = load(results, "fmnist", s, alpha)
            g, m, sd_, _ = curve_wall(runs, 2400.0)
            ax.plot(g, m, label=LABEL[s], color=COLOR[s], lw=LW.get(s, DEFAULT_LW))
            ax.fill_between(g, m - sd_, m + sd_, color=COLOR[s], alpha=0.12, lw=0)
        for T in (300, 600, 1200, 2400):
            ax.axvline(T, ls=":", color="0.55", lw=0.9)
        ax.set_xlim(0, 2400)
        ax.set_ylim(0.05, 0.90)
        style_axis(ax, "Simulated wall-clock time (s)", "", "bd"[row])
        ax.set_title(rf"FashionMNIST, $\alpha={alpha}$: simulated wall-clock", fontsize=10.5)
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.4, handlelength=2.2)
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.99))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig1_rounds_vs_wallclock.{ext}"), dpi=dpi)
    plt.close(fig)


def make_fig4(results, outdir, dpi=300):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4))
    panels = [("cifar", "0.1", "a"), ("cifar", "0.5", "b"), ("fmnist", "0.1", "c"), ("fmnist", "0.5", "d")]
    handles, labels = None, None
    for k, (ds, alpha, letter) in enumerate(panels):
        ax = axes[k // 2][k % 2]
        tmax = 3000.0 if ds == "cifar" else 3000.0
        for s in STRATS6:
            runs = load(results, ds, s, alpha)
            g, m, sd_, _ = curve_wall(runs, tmax)
            ax.plot(g, m, label=LABEL[s], color=COLOR[s], lw=LW.get(s, DEFAULT_LW))
            ax.fill_between(g, m - sd_, m + sd_, color=COLOR[s], alpha=0.12, lw=0)
        for T in (300, 600, 1200, 2400):
            ax.axvline(T, ls=":", color="0.55", lw=0.9)
        ax.set_xlim(0, tmax)
        if ds == "cifar":
            ax.set_ylim(0.08, 0.52)
        else:
            ax.set_ylim(0.05, 0.92)
        style_axis(ax, "Simulated wall-clock time (s)", "Test accuracy", letter)
        name = "CIFAR-10" if ds == "cifar" else "FashionMNIST"
        ax.set_title(rf"{name}, $\alpha={alpha}$", fontsize=10.5)
        if k == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=9.0, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.1, handlelength=2.0)
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.99))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig4_deadline_vs_oort_wallclock.{ext}"), dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", default=os.path.join(os.path.dirname(here), "results"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(here), "outputs", "manuscript_figs"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    make_fig1(args.results, args.out, args.dpi)
    make_fig4(args.results, args.out, args.dpi)
    print("written to", args.out)
    for f in sorted(os.listdir(args.out)):
        print("  ", f, os.path.getsize(os.path.join(args.out, f)))


if __name__ == "__main__":
    main()
