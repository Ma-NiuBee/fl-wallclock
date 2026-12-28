"""Analytic per-round feasibility preflight for DeadlineFed (no training, reads only data indices).

For each (dataset, alpha, seed, tau) it replays the exact feasibility arithmetic of
DeadlineStrategy.select (fedsim/strategies.py) for the 100 client profiles of that seed and
reports how many clients have at least one grid keep-ratio whose round (compute + download +
upload) fits inside tau.  Used as the A4 preflight gate before launching a budget sweep or a
re-run with a newly calibrated per_sample_time.

Usage:
    python tools/probe_feasibility.py --dataset cifar10 --alpha 0.1 --tau 3,5,8,15,30 --t 0.0014
    python tools/probe_feasibility.py --dataset cifar10 --alpha 0.1 --tau 3 --t-scan
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.data import build_client_indices, load_datasets
from fedsim.models import build_model
from fedsim.strategies import GRID
from fedsim.systems import (comm_seconds, compressed_bytes, compute_seconds, dense_bytes,
                            make_profiles, model_numel)


def feasible_count(sizes, profiles, numel, tau, t_per_sample, epochs=1):
    dense = dense_bytes(numel)
    n_feasible = 0
    for n, p in zip(sizes, profiles):
        if n <= 0:
            continue
        ct = compute_seconds(n, epochs, t_per_sample, p.speed)
        down = comm_seconds(dense, p.bw_down_mb)
        allowed_up = tau - ct - down
        if allowed_up <= 0:
            continue
        ok = any(comm_seconds(compressed_bytes(numel, g), p.bw_up_mb) <= allowed_up + 1e-9
                 for g in GRID)
        if ok:
            n_feasible += 1
    return n_feasible


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--tau", default="3,5,8,15,30")
    p.add_argument("--t", type=float, default=1.843e-4, help="per_sample_time (s/sample)")
    p.add_argument("--t-scan", action="store_true", help="scan a fixed grid of t values")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--num_clients", type=int, default=100)
    p.add_argument("--median_bw_mb", type=float, default=0.65)
    p.add_argument("--speed_sigma", type=float, default=0.6)
    p.add_argument("--bw_sigma", type=float, default=0.8)
    p.add_argument("--slow_frac", type=float, default=0.1)
    p.add_argument("--slow_factor", type=float, default=0.1)
    p.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    args = p.parse_args()

    train_ds, test_ds, kind = load_datasets(args.dataset, args.data_dir)
    numel = model_numel(build_model(kind))
    print(f"dataset={args.dataset} model={kind} params={numel} dense_bytes={dense_bytes(numel)} "
          f"GRID={GRID}")
    taus = [float(x) for x in args.tau.split(",")]
    t_values = [0.1843e-3, 1.0e-3, 1.4e-3, 1.843e-3, 3.0e-3] if args.t_scan else [args.t]
    for t in t_values:
        print(f"\nper_sample_time = {t:.6e} s/sample")
        print("seed | sizes(min/med/max) | " + " | ".join(f"feasible@{tau:g}s" for tau in taus))
        for seed in [int(s) for s in args.seeds.split(",")]:
            sizes = build_client_indices(train_ds, args.num_clients, args.alpha, seed)
            sizes = [len(i) for i in sizes]
            active = [s for s in sizes if s > 0]
            profiles = make_profiles(args.num_clients, args.speed_sigma, args.bw_sigma,
                                     args.slow_frac, args.slow_factor, args.median_bw_mb, seed)
            counts = [feasible_count(sizes, profiles, numel, tau, t, args.epochs) for tau in taus]
            med = sorted(active)[len(active) // 2]
            print(f"{seed:4d} | {min(active)}/{med}/{max(active)} | " + " | ".join(f"{c:5d}" for c in counts))


if __name__ == "__main__":
    main()
