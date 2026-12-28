"""Lightweight regression tests for the strategy layer (review item D4).

Run:  python tools/test_strategies.py
Checks:
  1. top-k payload bytes = 8 bytes * kept coordinates (dense when keep >= 1) and
     the exact top-k operator keeps k = round(keep * d) coordinates, with the
     removed energy <= (1 - keep) * ||x||^2.
  2. Power-of-Choice selects the candidates with the HIGHEST proxy loss.
  3. DeadlineFed with a feasible budget returns `per_round` clients, grid keep
     ratios, and every selected client's predicted time <= budget; with a tight
     budget it selects only feasible clients (all <= budget).
  4. DeadlineFed with an infeasible budget hits the defensive fallback
     (1 client, smallest grid ratio, last_info.feasible_n == 0, fallback == 1).
  5. A short deadline run logs feasible_n / fallback / over_budget_s /
     selection-profile columns, with zero over-budget time when feasible.
"""
import csv
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedsim.simulator import Config, Simulator          # noqa: E402
from fedsim.strategies import (DeadlineStrategy, GRID,  # noqa: E402
                               POCStrategy, topk_compress)
from fedsim.systems import compressed_bytes             # noqa: E402


def _sim(**kw):
    base = dict(dataset="synthetic", num_clients=12, per_round=3, rounds=1,
                synthetic_n=240, synthetic_test=40, epochs=1, batch_size=16,
                lr=0.05, proxy_samples=8, per_sample_time=0.000184,
                median_bw_mb=0.65, seed=0, num_threads=1, eval_every=1)
    base.update(kw)
    return Simulator(Config(**base))


def _times(sim, cid, ratio):
    p = sim.profiles[cid]
    ct = sim.compute_seconds_for(cid)
    down = sim.comm_seconds(sim.dense_bytes, p.bw_down_mb)
    up = sim.comm_seconds(sim.compressed_bytes(ratio), p.bw_up_mb)
    return ct + down + up


def test_topk_bytes():
    assert compressed_bytes(1000, 0.1) == 100 * 8
    assert compressed_bytes(235146, 0.1) == 23515 * 8 == 188120
    assert compressed_bytes(1000, 1.0) == 4000
    x = torch.randn(500)
    sparse, res = topk_compress([x], 0.1)
    k = int(round(0.1 * 500))
    assert int((sparse[0] != 0).sum()) == k, (sparse[0] != 0).sum()
    assert torch.allclose(sparse[0] + res[0], x)
    assert float((res[0] ** 2).sum()) <= (1 - 0.1) * float((x ** 2).sum()) + 1e-6
    # global top-k across several tensors
    xs = [torch.randn(40, 10), torch.randn(600)]
    sp, _ = topk_compress(xs, 0.25)  # 1000 params -> 250 kept
    assert sum(int((t != 0).sum()) for t in sp) == 250


def test_poc_selects_highest_loss():
    sim = _sim(strategy="poc", poc_candidates=8, per_round=3)
    strat = POCStrategy(sim.cfg)
    pool_seen = []

    def fake_losses(cids):
        pool_seen.extend(int(c) for c in cids)
        return {int(c): float((int(c) * 7) % 11) for c in cids}

    sim.client_losses = fake_losses
    chosen, _ = strat.select(sim, 1)
    assert len(chosen) == 3
    assert len(pool_seen) == 8
    losses = {int(c): float((int(c) * 7) % 11) for c in pool_seen}
    top3 = sorted(pool_seen, key=lambda c: -losses[c])[:3]
    assert chosen == top3, (chosen, top3, losses)
    assert [losses[c] for c in chosen] == sorted([losses[c] for c in chosen], reverse=True)
    assert min(losses[c] for c in chosen) >= max(
        losses[c] for c in pool_seen if c not in chosen)


def test_deadline_feasible_and_tight():
    sim = _sim(strategy="deadline", time_budget=1e9)
    active = [int(c) for c in sim.active_ids]
    tmin = [_times(sim, c, GRID[-1]) for c in active]
    tfull = [_times(sim, c, 1.0) for c in active]

    # (a) loose budget: everyone feasible, per_round clients, times <= B
    B = max(tfull) + 1.0
    sim.cfg.time_budget = B
    strat = DeadlineStrategy(sim.cfg)
    sel, ratios = strat.select(sim, 1)
    assert strat.last_info == {"feasible_n": len(active), "fallback": 0}
    assert len(sel) == sim.per_round
    for c in sel:
        assert ratios[c] in GRID
        assert _times(sim, c, ratios[c]) <= B + 1e-9
        feas = [g for g in GRID if _times(sim, c, g) <= B + 1e-9]
        assert ratios[c] == max(feas)

    # (b) tight budget: some clients infeasible; only feasible ones selected
    B = float(np.median(tmin)) + 1e-6
    sim.cfg.time_budget = B
    expected_feasible = [c for c in active if _times(sim, c, GRID[-1]) <= B + 1e-9]
    strat = DeadlineStrategy(sim.cfg)
    sel, ratios = strat.select(sim, 1)
    assert 0 < len(expected_feasible) < len(active)
    assert strat.last_info == {"feasible_n": len(expected_feasible), "fallback": 0}
    assert len(sel) == min(sim.per_round, len(expected_feasible))
    assert all(c in expected_feasible for c in sel)
    for c in sel:
        assert _times(sim, c, ratios[c]) <= B + 1e-9


def test_deadline_infeasible_fallback():
    sim = _sim(strategy="deadline", time_budget=1e9)
    active = [int(c) for c in sim.active_ids]
    B = 0.5 * min(_times(sim, c, GRID[-1]) for c in active)
    sim.cfg.time_budget = B
    strat = DeadlineStrategy(sim.cfg)
    sel, ratios = strat.select(sim, 1)
    assert strat.last_info == {"feasible_n": 0, "fallback": 1}
    assert len(sel) == 1 and ratios[sel[0]] == GRID[-1]


def test_deadline_round_logging():
    with tempfile.TemporaryDirectory() as td:
        sim = _sim(strategy="deadline", time_budget=1e9, rounds=2, out_dir=td,
                   out_name="deadline_test")
        active = [int(c) for c in sim.active_ids]
        B = max(_times(sim, c, 1.0) for c in active) + 1.0
        sim.cfg.time_budget = B
        sim.run()
        with open(os.path.join(td, "deadline_test", "history.csv"),
                  newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        for r in rows[1:]:
            assert int(r["n_selected"]) == sim.per_round
            assert int(r["feasible_n"]) == len(active)
            assert int(r["fallback"]) == 0
            assert float(r["over_budget_s"]) == 0.0
            assert float(r["round_time_s"]) <= B + 1e-3
            assert 0.0 <= float(r["sel_slow_frac"]) <= 1.0
            assert float(r["sel_mean_samples"]) > 0
            assert float(r["sel_mean_bw"]) > 0


if __name__ == "__main__":
    tests = [test_topk_bytes, test_poc_selects_highest_loss,
             test_deadline_feasible_and_tight, test_deadline_infeasible_fallback,
             test_deadline_round_logging]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("ALL STRATEGY TESTS OK")
