# -*- coding: utf-8 -*-
"""Minimal REAL wall-clock sanity for the wall-clock model (ADDITIVE, 2026-12-25).

What is real and what is emulated
---------------------------------
REAL: each round's local training runs concurrently in 10 worker processes (one per selected
      client, torch intra-op threads = 1 per worker); the per-round elapsed time is measured
      with time.perf_counter(); the global model is really updated with the returned deltas;
      the strategy really selects clients and (for DeadlineFed) really checks feasibility.
EMULATED: communication. There is no socket / real network: each client's up+downlink time is a
      real-time sleep of length bytes / bandwidth using the SAME profile bandwidths the simulator
      uses (dense downlink, uplink payload = compressed_bytes(keep)). The sleep starts when that
      client's compute has finished, so the round ends at max_i(compute_done_i + down_i + up_i),
      i.e. the concurrency structure assumed by the simulator (never faster than the slowest
      client), but with no packet-level effects (retransmission, congestion, straggler drift).

Settings (FashionMNIST, alpha=0.1, MLP, 100 clients, 10 per round, 200 rounds, eval_every=1,
epochs=1, lr=0.05, batch=32): strategies fedavg / stc (keep_ratio=0.1) / deadline (tau=3.0 s),
seeds 0,1,2 (paired with the simulated runs). To make the real compute of this laptop match the
simulator's compute model, compute heterogeneity is switched OFF (speed_sigma=0.0, slow_frac=0.0
=> all speeds = 1.0); bandwidth heterogeneity stays ON (bw_sigma=0.8, median 0.65 MB/s, profile
bandwidths from seed+777). per_sample_time = t_ref is measured on THIS machine in a warm-up
phase with the same 10-worker concurrency (OLS slope of worker-measured per-client time on the
number of local samples), so the comparison tests the wall-clock ACCOUNTING (compute + comm,
max over concurrent clients), not the generalisation of t_ref to other hardware.

Usage:
    python tools/real_clock_sanity.py                 # full run (no other heavy job should run!)
    python tools/real_clock_sanity.py --rounds 2 --strategies fedavg --seeds 0 --tag smoke
"""
import argparse
import csv
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.simulator import Config, Simulator   # noqa: E402
from fedsim.systems import compressed_bytes      # noqa: E402

_W = {}


def _init_worker(data_dir):
    torch.set_num_threads(1)
    from fedsim.data import load_datasets
    train_ds, _, kind = load_datasets("fmnist", data_dir)
    _W["train"] = train_ds
    _W["kind"] = kind


def _worker_job(job):
    """Local training in a worker process. Returns (delta_flat float32 array, elapsed_s, n)."""
    params_flat, indices, lr, batch_size, epochs, seed = job
    t0 = time.perf_counter()
    from fedsim.models import build_model
    model = build_model(_W["kind"])
    with torch.no_grad():
        off = 0
        for p in model.parameters():
            num = p.numel()
            p.copy_(torch.from_numpy(params_flat[off:off + num]).reshape(p.shape))
            off += num
    model.train()
    torch.manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loader = DataLoader(Subset(_W["train"], indices), batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
    delta = torch.cat([(p.detach() - torch.from_numpy(params_flat[o:o + p.numel()]).reshape(p.shape)).reshape(-1)
                       for p, o in zip(model.parameters(), _offsets(model))]).numpy().astype(np.float32, copy=False)
    return delta, time.perf_counter() - t0, len(indices)


def _offsets(model):
    off, out = 0, []
    for p in model.parameters():
        out.append(off)
        off += p.numel()
    return out


def _flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().astype(np.float32, copy=False)


def _unflat(flat, model):
    out, off = [], 0
    for p in model.parameters():
        num = p.numel()
        out.append(torch.from_numpy(np.ascontiguousarray(flat[off:off + num])).reshape(p.shape).clone())
        off += num
    return out


def _sleep_client(comm_s):
    time.sleep(comm_s)
    return time.perf_counter()


def calibrate(pool, sim_like_cfg, n_rounds=12):
    """Warm-up: 10 concurrent workers per round, random 10 clients, measure worker-side compute."""
    rng = np.random.default_rng(20261225)
    active = list(range(sim_like_cfg.num_clients))
    ns, ts = [], []
    # client sizes from the same Dirichlet partition as the runs (seed 0, alpha of the config)
    from fedsim.data import build_client_indices
    torch.manual_seed(0)
    train_ds, _, _ = _dummy_load()
    idx = build_client_indices(train_ds, sim_like_cfg.num_clients, sim_like_cfg.alpha, sim_like_cfg.seed)
    params = _flat(_proto_model())
    for _ in range(n_rounds):
        chosen = [int(c) for c in rng.choice(active, size=sim_like_cfg.per_round, replace=False)]
        jobs = [(params, idx[c].tolist(), sim_like_cfg.lr, sim_like_cfg.batch_size, sim_like_cfg.epochs, 0) for c in chosen]
        t0 = time.perf_counter()
        futs = [pool.submit(_worker_job, j) for j in jobs]
        for f in futs:
            _, dt, n = f.result()
            ts.append(dt)
            ns.append(n)
    ns_a = np.array(ns, float)
    ts_a = np.array(ts, float)
    slope, intercept = np.polyfit(ns_a, ts_a, 1)
    return {"t_ref": float(slope), "intercept": float(intercept),
            "median_ct_over_n": float(np.median(ts_a / ns_a)), "n_samples_measured": int(len(ts_a)),
            "ns_min": int(ns_a.min()), "ns_max": int(ns_a.max()), "mean_ct": float(ts_a.mean())}


def _proto_model():
    from fedsim.models import build_model
    return build_model("mlp")


_D = {}


def _dummy_load():
    from fedsim.data import load_datasets
    if "ds" not in _D:
        tr, te, kind = load_datasets("fmnist", _D["data_dir"])
        _D["ds"] = (tr, te, kind)
    return _D["ds"]


def run_one(cfg, pool, sleeper, options):
    sim = Simulator(cfg)
    sim.model.train()
    out_dir = os.path.join(cfg.out_dir, cfg.out_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    strat = sim.strategy
    loss0, acc0 = sim.evaluate()
    print(f"[sanity {cfg.out_name}] round 0 acc={acc0:.4f} t_ref={cfg.per_sample_time:.6g}", flush=True)

    hist, timing = [], []
    t_wall_real = 0.0
    t_wall_pred = 0.0
    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        sel, ratios = strat.select(sim, r)
        params = _flat(sim.model).copy()
        jobs = {}
        for cid in sel:
            keep = float(ratios.get(cid, 1.0))
            job = (params, sim.client_indices[int(cid)].tolist(), cfg.lr, cfg.batch_size, cfg.epochs,
                   int(cfg.seed) * 1000 + r * 100 + int(cid))
            jobs[pool.submit(_worker_job, job)] = int(cid)
        # predicted per-client terms (the simulator's formula, with the measured t_ref)
        pred = {}
        for cid in sel:
            cid = int(cid)
            keep = float(ratios.get(cid, 1.0))
            p = sim.profiles[cid]
            ct = sim.compute_seconds_for(cid)
            down = sim.comm_seconds(sim.dense_bytes, p.bw_down_mb)
            up = sim.comm_seconds(sim.compressed_bytes(keep), p.bw_up_mb)
            pred[cid] = (ct, down, up, keep)
        comm_futs = {}
        deltas, fin = {}, {}
        for fut in as_completed(jobs):
            cid = jobs[fut]
            delta, dt_worker, n_i = fut.result()
            fin[cid] = time.perf_counter() - t0
            deltas[cid] = (delta, fin[cid], dt_worker)
            _, down, up, _ = pred[cid]
            comm_futs[cid] = sleeper.submit(_sleep_client, down + up)
        comm_done = {}
        for cid, f in comm_futs.items():
            comm_done[cid] = f.result() - t0
        round_real = max(comm_done.values())
        t_wall_real += round_real

        # ---- aggregate exactly as the simulator would ----
        updates = []
        up_b, down_b = 0, 0
        for cid in sel:
            cid = int(cid)
            delta_flat, fin_rel, dt_worker = deltas[cid]
            keep = pred[cid][3]
            delta = _unflat(delta_flat, sim.model)
            payload = strat.transform_delta(sim, cid, delta, keep)
            n = len(sim.client_indices[cid])
            updates.append({"cid": cid, "weight": n, "payload": payload, "keep_ratio": keep})
        round_pred = max(sum(pred[int(c)][:3]) for c in sel)
        t_wall_pred += round_pred
        # simulated durations use model counts, identical to simulator.run()
        strat.aggregate(sim, updates)
        info = getattr(strat, "last_info", {})
        if r % cfg.eval_every == 0:
            loss, acc = sim.evaluate()
        else:
            loss, acc = float("nan"), float("nan")
        n_slow = int(round(cfg.slow_frac * cfg.num_clients))
        sel_slow = float(np.mean([1.0 if int(c) < n_slow else 0.0 for c in sel])) if sel else 0.0
        sel_n = float(np.mean([len(sim.client_indices[int(c)]) for c in sel])) if sel else 0.0
        sel_bw = float(np.mean([sim.profiles[int(c)].bw_up_mb for c in sel])) if sel else 0.0
        has_budget = cfg.strategy == "deadline" and cfg.time_budget is not None and float(cfg.time_budget) > 0
        row = {"round": r, "wall_time_s": round(t_wall_pred, 4), "round_time_s": round(round_pred, 4),
               "bytes_up": int(sum(sim.compressed_bytes(pred[int(c)][3]) for c in sel)),
               "bytes_down": int(len(sel) * sim.dense_bytes), "n_selected": len(sel),
               "avg_keep": round(float(np.mean([pred[int(c)][3] for c in sel])), 4),
               "test_loss": round(loss, 6), "test_acc": round(acc, 6),
               "feasible_n": info.get("feasible_n", ""), "fallback": info.get("fallback", ""),
               "over_budget_s": (round(max(0.0, round_pred - float(cfg.time_budget)), 4) if has_budget else ""),
               "sel_slow_frac": round(sel_slow, 4), "sel_mean_samples": round(sel_n, 2), "sel_mean_bw": round(sel_bw, 4)}
        hist.append(row)
        # ---- real timing diagnostics ----
        row_t = {"round": r, "real_round_s": round(round_real, 5), "pred_round_s": round(round_pred, 5),
                 "rel_err": round((round_real - round_pred) / round_pred, 5),
                 "max_worker_ct_s": round(max(v[2] for v in deltas.values()), 5),
                 "min_worker_ct_s": round(min(v[2] for v in deltas.values()), 5),
                 "mean_worker_ct_s": round(float(np.mean([v[2] for v in deltas.values()])), 5),
                 "max_compute_done_s": round(max(fin.values()), 5),
                 "pred_compute_max_s": round(max(pred[int(c)][0] for c in sel), 5),
                 "max_comm_s": round(max(pred[int(c)][1] + pred[int(c)][2] for c in sel), 5),
                 "max_client_lat_s": round(max(comm_done.values()), 5)}
        timing.append(row_t)
        if r % 10 == 0 or r == cfg.rounds:
            print(f"[sanity {cfg.out_name}] r={r} real={round_real:.3f}s pred={round_pred:.3f}s "
                  f"rel={(round_real - round_pred) / round_pred:+.1%} acc={acc:.4f} elapsed={time.perf_counter() - t0:.2f}", flush=True)

    # ---- write per-run csv ----
    def _write(path, rows):
        keys = []
        for rr in rows:
            for k in rr:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    _write(os.path.join(out_dir, "history.csv"), hist)
    _write(os.path.join(out_dir, "timing.csv"), timing)
    rel = np.array([t["rel_err"] for t in timing])
    rp = np.array([t["real_round_s"] for t in timing])
    pp = np.array([t["pred_round_s"] for t in timing])
    summary = {"name": cfg.out_name, "strategy": cfg.strategy, "seed": cfg.seed, "rounds": cfg.rounds,
               "real_round_mean_s": float(rp.mean()), "pred_round_mean_s": float(pp.mean()),
               "real_wall_total_s": float(rp.sum()), "pred_wall_total_s": float(pp.sum()),
               "rel_err_median": float(np.median(rel)), "rel_err_mean": float(rel.mean()),
               "abs_rel_err_median": float(np.median(np.abs(rel))), "abs_rel_err_mean": float(np.abs(rel).mean()),
               "abs_rel_err_p95": float(np.percentile(np.abs(rel), 95)),
               "pearson_r": float(np.corrcoef(rp, pp)[0, 1]) if rp.std() > 0 and pp.std() > 0 else float("nan"),
               "rounds_real_gt_pred": int((rp > pp).sum()),
               "warmed_up_true": True,
               "final_acc": hist[-1]["test_acc"]}
    with open(os.path.join(out_dir, "timing_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[sanity {cfg.out_name}] DONE mean real={rp.mean():.3f}s pred={pp.mean():.3f}s "
          f"absrel_med={summary['abs_rel_err_median']:.2%} final_acc={hist[-1]['test_acc']:.4f}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--alphas", default="0.1")
    ap.add_argument("--strategies", default="fedavg,stc,deadline")
    ap.add_argument("--cal-rounds", type=int, default=12)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results_sanity"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--t-ref", type=float, default=0.0, help="override measured t_ref (for replays/smoke)")
    args = ap.parse_args()
    _D["data_dir"] = args.data_dir

    # one Simulator for calibration sizes only (cheap: dataset load ~ seconds)
    base = dict(dataset="fmnist", epochs=1, lr=0.05, batch_size=32, num_clients=100,
                per_round=10, alpha=0.1, seed=0, num_threads=1, data_dir=args.data_dir,
                median_bw_mb=0.65, bw_sigma=0.8, speed_sigma=0.0, slow_frac=0.0, slow_factor=0.1,
                time_budget=0.0, keep_ratio=0.1)
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.data_dir,)) as pool, \
            ThreadPoolExecutor(max_workers=args.workers) as sleeper:
        if args.t_ref > 0:
            t_ref = args.t_ref
            cal = {"t_ref": t_ref, "source": "override"}
        else:
            cal = calibrate(pool, Config(**base), n_rounds=args.cal_rounds)
            t_ref = cal["t_ref"]
        print("CALIBRATION:", json.dumps(cal), flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        cal_path = os.path.join(args.out_dir, f"calibration{('_' + args.tag) if args.tag else ''}.json")
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump({"t_ref": t_ref, "calibration": cal, "base": base}, f, indent=2)

        summaries = []
        for al in args.alphas.split(","):
            for strat in args.strategies.split(","):
                for sd in args.seeds.split(","):
                    name = f"sanity_fmnist_{strat}_a{al}_s{sd}{('_' + args.tag) if args.tag else ''}"
                    kw = dict(base)
                    kw.update(seed=int(sd), alpha=float(al), strategy=strat, rounds=args.rounds,
                              per_sample_time=t_ref, out_dir=args.out_dir, out_name=name, eval_every=1)
                    if strat == "deadline":
                        kw.update(time_budget=3.0)
                    if strat == "stc":
                        kw.update(keep_ratio=0.1)
                    cfg = Config(**kw)
                    summaries.append(run_one(cfg, pool, sleeper, vars(args)))
                    with open(os.path.join(args.out_dir, f"all_summaries{('_' + args.tag) if args.tag else ''}.json"), "w", encoding="utf-8") as f:
                        json.dump({"t_ref": t_ref, "t_ref_cal": cal, "summaries": summaries,
                                   "elapsed_s": time.time() - t_start}, f, indent=2)
                # per-strategy partial done
    print("ALL SANITY RUNS DONE elapsed %.1f min" % ((time.time() - t_start) / 60.0), flush=True)


if __name__ == "__main__":
    main()
