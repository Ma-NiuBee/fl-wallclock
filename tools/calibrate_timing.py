"""Calibrate the compute constant `per_sample_time` on this machine.

It runs the exact local-training code path of Simulator._local_train (same model, SGD,
batch size, DataLoader) on real clients from the target partition, times each client for
several repetitions, and fits  time = intercept + slope * n_samples  by least squares.
The slope is the measured seconds per sample-epoch at speed=1 (the simulator's reference
device), i.e. the value to pass as --per_sample_time.  It also measures the cost of one
server-side evaluation pass and of one sequential 'real round' on this laptop.

Usage:
    python tools/calibrate_timing.py --dataset fmnist --alpha 0.1 --seed 0 --threads 4
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.data import build_client_indices, load_datasets
from fedsim.models import build_model
from fedsim.systems import make_profiles, model_numel


def train_one_client(model, ds, indices, batch_size, lr, epochs, threads):
    torch.set_num_threads(threads)
    m = copy.deepcopy(model)
    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    loader = DataLoader(Subset(ds, indices.tolist()), batch_size=batch_size, shuffle=True)
    t0 = time.perf_counter()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss = F.cross_entropy(m(x), y)
            loss.backward()
            opt.step()
    return time.perf_counter() - t0


def eval_test(model, test_ds, threads):
    torch.set_num_threads(threads)
    model.eval()
    loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            model(x)
    return time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="fmnist")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_clients", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n_clients_measure", type=int, default=12)
    p.add_argument("--bw_mb", type=float, default=0.626,
                   help="measured median bandwidth in MB/s (see calibration report)")
    p.add_argument("--out", default=os.path.join(ROOT, "calibration", "timing_calibration.json"))
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    train_ds, test_ds, kind = load_datasets(args.dataset, args.data_dir)
    idx = build_client_indices(train_ds, args.num_clients, args.alpha, args.seed)
    sizes = np.array([len(i) for i in idx])
    active = np.where(sizes > 0)[0]
    print(f"dataset={args.dataset} alpha={args.alpha} seed={args.seed} "
          f"active_clients={len(active)} size[min/med/max]={sizes[active].min()}/"
          f"{int(np.median(sizes[active]))}/{sizes[active].max()}")

    torch.manual_seed(args.seed)
    model = build_model(kind)
    print(f"model={kind} params={model_numel(model)} threads={args.threads}")

    # Pick clients spread over the size distribution (quantiles of the active sizes).
    order = active[np.argsort(sizes[active])]
    pick = np.unique(np.linspace(0, len(order) - 1, args.n_clients_measure).astype(int))
    rows = []
    for c in pick:
        cid = int(order[c])
        n = int(sizes[cid])
        ts = []
        for rep in range(args.reps + 1):          # first rep is warm-up, discarded
            t = train_one_client(model, train_ds, idx[cid], args.batch_size, args.lr,
                                 args.epochs, args.threads)
            if rep > 0:
                ts.append(t)
        med = float(np.median(ts))
        rows.append({"client": cid, "n_samples": n, "train_time_s_median": med,
                     "train_time_s_all": ts, "ms_per_sample": med / n * 1e3})
        print(f"  client {cid:3d} n={n:4d} train={med:.4f}s ({med/n*1e3:.4f} ms/sample)")

    x = np.array([r["n_samples"] for r in rows], dtype=float)
    y = np.array([r["train_time_s_median"] for r in rows], dtype=float)
    A = np.vstack([np.ones_like(x), x]).T
    intercept, slope = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = intercept + slope * x
    rel_err = np.abs(pred - y) / np.maximum(y, 1e-12)

    eval_times = [eval_test(model, test_ds, args.threads) for _ in range(3)]
    eval_med = float(np.median(eval_times))

    # One "real round" on this laptop: train 10 random active clients sequentially,
    # timing each client separately (the FL round ends when the slowest client finishes).
    rng = np.random.default_rng(args.seed + 12345)
    sel = [int(c) for c in rng.choice(active, size=min(10, len(active)), replace=False)]
    client_times = []
    for cid in sel:
        t = train_one_client(model, train_ds, idx[cid], args.batch_size, args.lr,
                             args.epochs, args.threads)
        client_times.append(t)
    # communication seconds at measured bandwidth (median_bw_mb; see calibration report)
    bw = args.bw_mb
    numel = model_numel(model)
    down_s = numel * 4 / (bw * 1e6)
    up_s = numel * 4 / (bw * 1e6)
    real_round = float(max(client_times) + down_s + up_s)

    out = {
        "dataset": args.dataset, "alpha": args.alpha, "seed": args.seed,
        "threads": args.threads, "batch_size": args.batch_size, "lr": args.lr,
        "epochs": args.epochs, "model": kind, "params": numel,
        "clients": rows,
        "fit_intercept_s": float(intercept),
        "per_sample_time_s": float(slope),
        "fit_rel_error_median": float(np.median(rel_err)),
        "fit_rel_error_max": float(np.max(rel_err)),
        "eval_test_time_s_median": eval_med,
        "real_round_clients": sel,
        "real_round_client_train_times_s": client_times,
        "bw_mb_assumed": bw,
        "comm_down_s": down_s, "comm_up_dense_s": up_s,
        "real_round_wall_s": real_round,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    csv_path = args.out.replace(".json", ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["client", "n_samples", "train_time_s_median",
                                          "ms_per_sample"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"FIT: time = {intercept*1e3:.3f} ms + {slope*1e3:.4f} ms/sample * n "
          f"(median rel err {np.median(rel_err)*100:.1f}%)")
    print(f"per_sample_time = {slope:.6e} s/sample  -> {args.out}")
    print(f"eval_test_time (10k test set) median = {eval_med:.3f}s")
    print(f"real round: max client train {max(client_times):.3f}s + comm "
          f"{down_s+up_s:.3f}s = {real_round:.3f}s -> {csv_path}")


if __name__ == "__main__":
    main()
