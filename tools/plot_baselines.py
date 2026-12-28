"""D1.3: baseline curves aggregated over seeds (mean +/- std band).

For each alpha it draws two panels: accuracy vs communication rounds and accuracy vs
simulated wall-clock time, one line per strategy (fedavg/fedprox/stc/poc, default).
It also writes a summary CSV (final/best accuracy, wall time, uploaded bytes).

Metric definitions (fixed conventions, cited in the reports):
  * acc@T (step convention) = accuracy of the last evaluation checkpoint whose
    wall_time_s <= T; NaN if the run has no checkpoint <= T, and NaN for seeds whose
    run ended before T (right-censored; the seed is excluded from the seed mean).
    Values in the summary CSV are the nanmean over seeds that are not censored.
  * final_acc = test_acc of the last row of history.csv (round = cfg.rounds).
  * best_acc  = max test_acc over rounds >= 1.
  * per-round time summary (reported in D1.1 §5.2 / Gate table) =
    mean(round_time_s over rounds 1..cfg.rounds) per seed, then mean over seeds.
"""
import argparse
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COLORS = {"fedavg": "#4C78A8", "fedprox": "#F58518", "stc": "#54A24B",
          "poc": "#E45756", "deadline": "#B279A2"}
LABELS = {"fedavg": "FedAvg", "fedprox": "FedProx (mu=0.1)", "stc": "STC (top-k 10% + EF)",
          "poc": "Power-of-Choice", "deadline": "DeadlineFed"}


def load_history(path):
    rounds, times, accs = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc", "") == "":
                continue
            rounds.append(int(r["round"]))
            times.append(float(r["wall_time_s"]))
            accs.append(float(r["test_acc"]))
    return np.array(rounds), np.array(times), np.array(accs)


def step_at(times, accs, grid, start):
    """Accuracy observed at the largest eval time <= t; NaN before first eval / after the run ends."""
    out = np.full_like(grid, np.nan, dtype=float)
    for i, g in enumerate(grid):
        if g > times[-1] + 1e-9:
            continue
        k = np.searchsorted(times, g, side="right") - 1
        if k >= 0:
            out[i] = accs[k]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    p.add_argument("--dataset", default="fmnist")
    p.add_argument("--alphas", default="0.1,0.5")
    p.add_argument("--strategies", default="fedavg,fedprox,stc,poc")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "figures"))
    p.add_argument("--tag", default="D1_基线曲线")
    args = p.parse_args()

    alphas = [float(a) for a in args.alphas.split(",")]
    strategies = args.strategies.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    summary = []
    panels = []
    for alpha in alphas:
        data = {}
        for s in strategies:
            runs = []
            for seed in seeds:
                d = os.path.join(args.results_root, f"{args.dataset}_{s}_a{alpha}_s{seed}")
                hp = os.path.join(d, "history.csv")
                if os.path.isfile(hp):
                    runs.append(load_history(hp))
            if runs:
                data[s] = runs
        if not data:
            print(f"alpha={alpha}: no runs found")
            continue

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        # ---------------- accuracy vs rounds ----------------
        ax = axes[0]
        for s, runs in data.items():
            rounds = runs[0][0]
            acc = np.vstack([r[2] for r in runs])
            mean, std = acc.mean(0), acc.std(0, ddof=1) if acc.shape[0] > 1 else np.zeros_like(acc.mean(0))
            ax.plot(rounds, mean, color=COLORS.get(s, None), lw=2.0,
                    label=f"{LABELS.get(s, s)} (n={len(runs)})")
            ax.fill_between(rounds, mean - std, mean + std, color=COLORS.get(s, "gray"),
                            alpha=0.18, lw=0)
        ax.set_xlabel("Communication rounds")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"Accuracy vs rounds (FashionMNIST, alpha={alpha})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

        # ---------------- accuracy vs wall-clock ----------------
        ax = axes[1]
        t_end = max(r[1][-1] for runs in data.values() for r in runs)
        grid = np.linspace(0, t_end, 300)
        for s, runs in data.items():
            curves = np.vstack([step_at(r[1], r[2], grid, 0.0) for r in runs])
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(curves, axis=0)
                std = np.nanstd(curves, axis=0, ddof=1) if curves.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(grid, mean, color=COLORS.get(s, None), lw=2.0,
                    label=f"{LABELS.get(s, s)} (n={len(runs)})")
            ax.fill_between(grid, mean - std, mean + std, color=COLORS.get(s, "gray"),
                            alpha=0.18, lw=0)
        ax.set_xlabel("Simulated wall-clock time (s)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"Accuracy vs wall-clock (FashionMNIST, alpha={alpha})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
        for a in axes:
            a.set_ylim(0, 1.0)
        fig.tight_layout()
        out_png = os.path.join(args.out_dir, f"{args.tag}_a{alpha}.png")
        fig.savefig(out_png, dpi=170, bbox_inches="tight")
        plt.close(fig)
        panels.append(out_png)
        print("saved:", out_png)

        for s, runs in data.items():
            finals = np.array([r[2][-1] for r in runs])
            bests = np.array([r[2][1:].max() for r in runs])
            wall = np.array([r[1][-1] for r in runs])
            # accuracy at fixed wall-clock checkpoints (mean across seeds)
            acc_t = {}
            for T in (300.0, 600.0, 1000.0):
                vals = [step_at(r[1], r[2], np.array([T]), 0.0)[0] for r in runs]
                acc_t[str(T)] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else float("nan")
            summary.append({
                "alpha": alpha, "strategy": s, "n_seeds": len(runs),
                "final_acc_mean": float(finals.mean()),
                "final_acc_std": float(finals.std(ddof=1)) if len(finals) > 1 else 0.0,
                "best_acc_mean": float(bests.mean()),
                "best_acc_std": float(bests.std(ddof=1)) if len(bests) > 1 else 0.0,
                "wall_time_100r_mean_s": float(wall.mean()),
                "wall_time_100r_std_s": float(wall.std(ddof=1)) if len(wall) > 1 else 0.0,
                "acc_at_300s": acc_t["300.0"], "acc_at_600s": acc_t["600.0"],
                "acc_at_1000s": acc_t["1000.0"],
            })

    # combined 2x2 figure across alphas if we have exactly 2
    if len(panels) == 2:
        from PIL import Image
        ims = [Image.open(p_) for p_ in panels]
        w = max(i.width for i in ims)
        h = sum(i.height for i in ims)
        comb = Image.new("RGB", (w, h), "white")
        y = 0
        for i in ims:
            comb.paste(i, (0, y))
            y += i.height
        comb_path = os.path.join(args.out_dir, f"{args.tag}_全部.png")
        comb.save(comb_path)
        print("saved:", comb_path)

    csv_path = os.path.join(args.out_dir, f"{args.tag}_summary.csv")
    if summary:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print("saved:", csv_path)
    with open(os.path.join(args.out_dir, f"{args.tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
