"""Plot accuracy vs rounds and accuracy vs wall-clock time for one or more runs."""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_history(run_dir):
    rows = []
    with open(os.path.join(run_dir, "history.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc", "") != "":
                rows.append((int(r["round"]), float(r["wall_time_s"]), float(r["test_acc"])))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out", default="")
    p.add_argument("--title", default="")
    args = p.parse_args()
    out_dir = args.out or args.run_dirs[0]
    os.makedirs(out_dir, exist_ok=True)

    series = []
    for d in args.run_dirs:
        name = os.path.basename(os.path.normpath(d))
        series.append((name, read_history(d)))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, rows in series:
        ax.plot([r for r, _, _ in rows], [a for _, _, a in rows], label=name)
    ax.set_xlabel("Communication rounds")
    ax.set_ylabel("Test accuracy")
    ax.set_title(args.title or "Accuracy vs rounds")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    f1 = os.path.join(out_dir, "acc_vs_rounds.png")
    fig.savefig(f1, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, rows in series:
        ax.plot([t for _, t, _ in rows], [a for _, _, a in rows], label=name)
    ax.set_xlabel("Simulated wall-clock time (s)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(args.title or "Accuracy vs wall-clock")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    f2 = os.path.join(out_dir, "acc_vs_wallclock.png")
    fig.savefig(f2, dpi=160)
    plt.close(fig)
    print("saved:", f1, f2)


if __name__ == "__main__":
    main()
