"""D1.2: statistics + figure of the Dirichlet (label-skew) client partition.

For alpha in {0.1, 0.5} (seed 0, 100 clients, FashionMNIST) it computes per-client
sample counts and class distributions, saves a per-client CSV, and draws a 2x2 figure:
left = sorted sample counts per client, right = per-client class proportion heatmap.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.data import build_client_indices, load_datasets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="fmnist")
    p.add_argument("--alphas", default="0.1,0.5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_clients", type=int, default=100)
    p.add_argument("--out", default=os.path.join(ROOT, "figures", "D1_数据划分统计.png"))
    p.add_argument("--csv", default=os.path.join(ROOT, "figures", "D1_数据划分统计.csv"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    args = p.parse_args()

    train_ds, _, _ = load_datasets(args.dataset, args.data_dir)
    labels = np.asarray(train_ds.targets)
    num_classes = int(labels.max()) + 1
    class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
                   "Shirt", "Sneaker", "Bag", "Ankle boot"]
    alphas = [float(a) for a in args.alphas.split(",")]

    stats = {}
    rows = []
    for alpha in alphas:
        parts = build_client_indices(train_ds, args.num_clients, alpha, args.seed)
        sizes = np.array([len(i) for i in parts])
        cls = np.zeros((args.num_clients, num_classes), dtype=int)
        for c, idx in enumerate(parts):
            if len(idx):
                cls[c] = np.bincount(labels[idx], minlength=num_classes)
        props = cls / np.maximum(cls.sum(1, keepdims=True), 1)
        active = sizes > 0
        ent = -(props[active] * np.log2(np.maximum(props[active], 1e-12))).sum(1)
        stats[str(alpha)] = {
            "active_clients": int(active.sum()),
            "size_min": int(sizes[active].min()), "size_median": float(np.median(sizes[active])),
            "size_max": int(sizes[active].max()), "size_mean": float(sizes[active].mean()),
            "n_classes_present_per_client_median": float(np.median((cls[active] > 0).sum(1))),
            "class_entropy_bits_median": float(np.median(ent)),
            "max_class_share_median": float(np.median(props[active].max(1))),
        }
        for c in range(args.num_clients):
            r = {"alpha": alpha, "client": c, "n_samples": int(sizes[c]),
                 "n_classes_present": int((cls[c] > 0).sum())}
            r.update({f"c{k}": int(cls[c, k]) for k in range(num_classes)})
            rows.append(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(args.out.replace(".png", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    fig, axes = plt.subplots(len(alphas), 2, figsize=(12, 4.2 * len(alphas)))
    for row_i, alpha in enumerate(alphas):
        parts = build_client_indices(train_ds, args.num_clients, alpha, args.seed)
        sizes = np.array([len(i) for i in parts])
        cls = np.zeros((args.num_clients, num_classes), dtype=int)
        for c, idx in enumerate(parts):
            if len(idx):
                cls[c] = np.bincount(labels[idx], minlength=num_classes)
        props = cls / np.maximum(cls.sum(1, keepdims=True), 1)

        ax = axes[row_i, 0]
        ax.bar(np.arange(args.num_clients), np.sort(sizes)[::-1], color="#4C78A8")
        ax.axhline(np.median(sizes), color="#E45756", ls="--", lw=1,
                   label=f"median = {np.median(sizes):.0f}")
        ax.set_xlabel("Client (sorted by sample count)")
        ax.set_ylabel("Samples per client")
        ax.set_title(f"alpha={alpha}: samples per client (min {sizes.min()}, max {sizes.max()})")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25, axis="y")

        ax = axes[row_i, 1]
        order = np.argsort(-sizes)
        im = ax.imshow(props[order], aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xlabel("Class")
        ax.set_ylabel("Client (sorted by sample count)")
        ax.set_xticks(range(num_classes))
        ax.set_xticklabels([c_.split("/")[0].split(" ")[0] for c_ in class_names], rotation=45,
                           ha="right", fontsize=8)
        ax.set_title(f"alpha={alpha}: per-client class proportion")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="proportion")
    fig.suptitle("FashionMNIST Dirichlet label-skew partition (100 clients, seed 0)", y=1.00)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved:", args.out, args.csv)


if __name__ == "__main__":
    main()
