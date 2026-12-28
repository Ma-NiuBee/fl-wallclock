"""Synchronous FL simulator with explicit wall-clock accounting."""
import copy
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import build_client_indices, load_datasets
from .models import build_model
from .strategies import make_strategy
from .systems import (comm_seconds, compressed_bytes, compute_seconds,
                      dense_bytes, make_profiles, model_numel)


@dataclass
class Config:
    # experiment
    dataset: str = "mnist"          # mnist | fmnist | cifar10 | synthetic
    strategy: str = "fedavg"        # fedavg | fedprox | stc | poc | deadline
    alpha: float = 0.1              # Dirichlet concentration (lower = more non-IID)
    num_clients: int = 100
    per_round: int = 10
    rounds: int = 100
    epochs: int = 1
    lr: float = 0.05
    batch_size: int = 32
    mu: float = 0.01                # FedProx proximal term
    keep_ratio: float = 0.1         # top-k ratio (stc); default ratio for deadline when budget=0
    seed: int = 0
    eval_every: int = 1
    # 2026-12-25 Stage 0 audit fix: torch DataLoader draws a base_seed from the GLOBAL
    # torch RNG even when shuffle=False, so evaluate() used to perturb the training
    # shuffle stream (and therefore the trajectory) whenever it ran. 1 = RNG-neutral
    # evaluation (dedicated generator; clean protocol, default). 0 = legacy behaviour,
    # only for bit-reproducing runs made before this fix.
    eval_rng_neutral: int = 1
    target_acc: float = 0.0         # used only by analysis scripts
    poc_candidates: int = 20
    proxy_samples: int = 64
    # wall-clock budget (seconds) per round; 0 = unlimited (used by deadline strategy)
    time_budget: float = 0.0
    # 2026-12-27 (v0.3, B2; PROVISIONAL, spec pending GPT): DeadlineFed mechanism ablations.
    # Only read when strategy == "deadline"; "main" reproduces the original behaviour exactly.
    ablation: str = "main"          # main | fixed_q | random_feasible
    ablation_q: float = 0.25        # keep ratio used by fixed_q (must be a GRID value)
    # system heterogeneity
    speed_sigma: float = 0.6
    bw_sigma: float = 0.8
    slow_frac: float = 0.1
    slow_factor: float = 0.1
    median_bw_mb: float = 1.5       # MB/s
    per_sample_time: float = 0.0    # seconds/sample at speed=1; 0 -> model default
    # io
    data_dir: str = "data"
    out_dir: str = "results"
    out_name: str = ""
    device: str = "cpu"
    num_threads: int = 4            # torch CPU threads per process; 0 -> all logical cores
    # synthetic / small-test overrides
    synthetic_n: int = 2000
    synthetic_test: int = 400


class Simulator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        torch.use_deterministic_algorithms(False)
        # For tiny MLPs on this laptop 4 threads is ~3x faster than 28 (benchmarked in
        # tools/calibrate_timing.py); the value is configurable for parallel sweeps.
        torch.set_num_threads(int(cfg.num_threads) if cfg.num_threads > 0
                              else max(1, os.cpu_count() or 1))

        train_ds, test_ds, kind = load_datasets(cfg.dataset, cfg.data_dir,
                                                 cfg.synthetic_n, cfg.synthetic_test)
        self.train_dataset, self.test_dataset, self.kind = train_ds, test_ds, kind
        self.client_indices = build_client_indices(train_ds, cfg.num_clients, cfg.alpha, cfg.seed)
        self.active_ids = [i for i, idx in enumerate(self.client_indices) if len(idx) > 0]
        self.per_round = max(1, min(cfg.per_round, len(self.active_ids)))
        self.model = build_model(kind).to(self.device)
        self.numel = model_numel(self.model)
        self.dense_bytes = dense_bytes(self.numel)

        self.profiles = make_profiles(cfg.num_clients, cfg.speed_sigma, cfg.bw_sigma,
                                      cfg.slow_frac, cfg.slow_factor, cfg.median_bw_mb, cfg.seed)
        self.rng = np.random.default_rng(cfg.seed + 12345)
        self.t_per_sample = (cfg.per_sample_time if cfg.per_sample_time > 0
                             else (0.25e-3 if kind == "mlp" else 3e-3))
        self.wall_time = 0.0
        self.strategy = make_strategy(cfg.strategy, cfg)
        self._proxy_x, self._proxy_y = {}, {}
        for cid in self.active_ids:
            idx = self.client_indices[cid][: cfg.proxy_samples]
            xs = torch.stack([self.train_dataset[int(i)][0] for i in idx])
            ys = torch.tensor([int(self.train_dataset[int(i)][1]) for i in idx])
            self._proxy_x[cid] = xs
            self._proxy_y[cid] = ys
        self.history = []

    # ---------- helpers ----------
    def compute_seconds_for(self, cid):
        return compute_seconds(len(self.client_indices[cid]), self.cfg.epochs,
                               self.t_per_sample, self.profiles[cid].speed)

    def comm_seconds(self, nbytes, bw_mb):
        return comm_seconds(nbytes, bw_mb)

    def compressed_bytes(self, ratio):
        return compressed_bytes(self.numel, ratio)

    def set_params(self, tensors):
        with torch.no_grad():
            for p, t in zip(self.model.parameters(), tensors):
                p.copy_(t)

    def client_losses(self, cids):
        self.model.eval()
        out = {}
        with torch.no_grad():
            for cid in cids:
                x, y = self._proxy_x[cid], self._proxy_y[cid]
                logits = self.model(x.to(self.device))
                out[cid] = float(F.cross_entropy(logits, y.to(self.device)).item())
        self.model.train()
        return out

    def client_loss_stats(self, cids):
        """Per-client (mean CE, mean squared per-sample CE) on the proxy samples (used by Oort).

        Additive helper (2026-12-25): existing strategies are untouched.
        """
        self.model.eval()
        out = {}
        with torch.no_grad():
            for cid in cids:
                x, y = self._proxy_x[cid], self._proxy_y[cid]
                logits = self.model(x.to(self.device))
                per = F.cross_entropy(logits, y.to(self.device), reduction="none")
                out[cid] = (float(per.mean().item()), float((per ** 2).mean().item()))
        self.model.train()
        return out

    def evaluate(self):
        if int(self.cfg.eval_rng_neutral):
            # Dedicated generator: DataLoader's iterator seed is drawn from `g`, so the
            # global torch RNG (used by the training shufflers) is left untouched.
            g = torch.Generator()
            g.manual_seed(0)
            loader = DataLoader(self.test_dataset, batch_size=512, shuffle=False, generator=g)
        else:
            loader = DataLoader(self.test_dataset, batch_size=512, shuffle=False)
        self.model.eval()
        loss_sum, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                out = self.model(x)
                loss_sum += float(F.cross_entropy(out, y, reduction="sum").item())
                correct += int((out.argmax(1) == y).sum().item())
                total += y.numel()
        self.model.train()
        return loss_sum / max(total, 1), correct / max(total, 1)

    def _local_train(self, cid, proximal):
        cfg = self.cfg
        model = copy.deepcopy(self.model)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
        gp = [p.detach().clone() for p in self.model.parameters()] if proximal else None
        loader = DataLoader(Subset(self.train_dataset, self.client_indices[cid].tolist()),
                            batch_size=cfg.batch_size, shuffle=True)
        for _ in range(cfg.epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(model(x), y)
                if proximal:
                    prox = torch.zeros((), device=self.device)
                    for p, g in zip(model.parameters(), gp):
                        prox = prox + ((p - g) ** 2).sum()
                    loss = loss + 0.5 * cfg.mu * prox
                loss.backward()
                opt.step()
        return model

    # ---------- main loop ----------
    def run(self):
        cfg = self.cfg
        out_dir = os.path.join(cfg.out_dir, cfg.out_name or
                               f"{cfg.dataset}_{cfg.strategy}_a{cfg.alpha}_s{cfg.seed}")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

        loss0, acc0 = self.evaluate()
        self.history.append({"round": 0, "wall_time_s": 0.0, "round_time_s": 0.0,
                             "bytes_up": 0, "bytes_down": 0, "n_selected": 0,
                             "avg_keep": 0.0, "test_loss": round(loss0, 6),
                             "test_acc": round(acc0, 6),
                             "feasible_n": "", "fallback": "", "over_budget_s": "",
                             "sel_slow_frac": "", "sel_mean_samples": "", "sel_mean_bw": ""})
        print(f"[{out_dir}] round 0 test_acc={acc0:.4f} (clients={len(self.active_ids)}, "
              f"per_round={self.per_round}, params={self.numel})", flush=True)
        t0 = time.time()

        for r in range(1, cfg.rounds + 1):
            sel, ratios = self.strategy.select(self, r)
            updates, durations = [], []
            up_b, down_b, rounds_wall = 0, 0, 0.0
            for cid in sel:
                keep = float(ratios.get(cid, 1.0))
                local = self._local_train(cid, self.strategy.proximal)
                delta = [lp.detach() - gp.detach()
                         for lp, gp in zip(local.parameters(), self.model.parameters())]
                payload = self.strategy.transform_delta(self, cid, delta, keep)
                n = len(self.client_indices[cid])
                updates.append({"cid": cid, "weight": n, "payload": payload, "keep_ratio": keep})
                p = self.profiles[cid]
                ct = self.compute_seconds_for(cid)
                down = self.comm_seconds(self.dense_bytes, p.bw_down_mb)
                up = self.comm_seconds(self.compressed_bytes(keep), p.bw_up_mb)
                durations.append(ct + down + up)
                up_b += self.compressed_bytes(keep)
                down_b += self.dense_bytes
            round_time = float(max(durations)) if durations else 0.0
            self.wall_time += round_time
            self.strategy.aggregate(self, updates)
            info = getattr(self.strategy, "last_info", {})
            n_slow = int(round(cfg.slow_frac * cfg.num_clients))
            sel_slow = (float(np.mean([1.0 if int(c) < n_slow else 0.0 for c in sel]))
                        if sel else 0.0)
            sel_n = (float(np.mean([len(self.client_indices[int(c)]) for c in sel]))
                     if sel else 0.0)
            sel_bw = (float(np.mean([self.profiles[int(c)].bw_up_mb for c in sel]))
                      if sel else 0.0)
            has_budget = cfg.strategy == "deadline" and cfg.time_budget is not None \
                and float(cfg.time_budget) > 0
            row = {"round": r, "wall_time_s": round(self.wall_time, 4),
                   "round_time_s": round(round_time, 4), "bytes_up": int(up_b),
                   "bytes_down": int(down_b), "n_selected": len(sel),
                   "avg_keep": round(float(np.mean([u["keep_ratio"] for u in updates])), 4),
                   "test_loss": "", "test_acc": "",
                   "feasible_n": info.get("feasible_n", ""),
                   "fallback": info.get("fallback", ""),
                   "over_budget_s": (round(max(0.0, round_time - float(cfg.time_budget)), 4)
                                     if has_budget else ""),
                   "sel_slow_frac": round(sel_slow, 3),
                   "sel_mean_samples": round(sel_n, 1),
                   "sel_mean_bw": round(sel_bw, 4)}
            if r % max(1, cfg.eval_every) == 0 or r == cfg.rounds:
                tl, ta = self.evaluate()
                row["test_loss"], row["test_acc"] = round(tl, 6), round(ta, 6)
                print(f"[{cfg.strategy}] round {r:04d} wall={self.wall_time:8.1f}s "
                      f"acc={ta:.4f} up={up_b/1e3:.0f}kB avg_keep={row['avg_keep']} "
                      f"real={time.time()-t0:.0f}s", flush=True)
            self.history.append(row)

        keys = list(self.history[0].keys())
        with open(os.path.join(out_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.history)
        print(f"done: real {time.time()-t0:.1f}s -> {out_dir}", flush=True)
        return out_dir
