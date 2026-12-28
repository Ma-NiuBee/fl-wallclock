"""Offline regression tests for the Oort-style baseline (ADDITIVE, 2026-12-25).

Run:  python tools/test_oort.py
Checks:
  1. statistical utility recorded by select() = |B_i| * sqrt(mean_k loss_k^2) on the proxy samples
     (computed independently here from simulator.client_loss_stats);
  2. aggregate() with a zero payload leaves the global model unchanged and records per-arm feedback
     (reward, time_stamp, count, explored set);
  3. the Oort duration used by the pacer equals the simulator's DENSE round duration
     (compute + down(dense) + up(dense));
  4. a 60-round synthetic run: per_round selections each round, dense payloads (keep == 1), every
     client explored at least once, exploration fraction decays by 0.98 per post-warm-up round
     (clamped at 0.2), pacer threshold stays a multiple of pacer_delta inside [pacer_delta, 100],
     and all history rows are valid.
"""
import math
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.simulator import Config, Simulator   # noqa: E402
from fedsim.strategies import OortStrategy       # noqa: E402


def _sim(**kw):
    base = dict(dataset="synthetic", num_clients=12, per_round=3, rounds=1,
                synthetic_n=240, synthetic_test=40, epochs=1, batch_size=16,
                lr=0.05, proxy_samples=8, per_sample_time=0.000184,
                median_bw_mb=0.65, seed=0, num_threads=1, eval_every=1,
                strategy="oort")
    base.update(kw)
    return Simulator(Config(**base))


def test_oort_utility_and_feedback():
    sim = _sim()
    strat = OortStrategy(sim.cfg)
    sel, ratios = strat.select(sim, 1)
    assert len(sel) == 3 and len(set(sel)) == 3 and all(0 <= c < 12 for c in sel), sel
    assert ratios == {}, ratios
    stats = sim.client_loss_stats(sel)
    for c in sel:
        exp = len(sim.client_indices[c]) * math.sqrt(stats[c][1])
        assert abs(strat._pending[c] - exp) <= 1e-4 * max(1.0, exp), (c, strat._pending[c], exp)
    w0 = [p.detach().clone() for p in sim.model.parameters()]
    updates = [{"cid": c, "weight": len(sim.client_indices[c]),
                "payload": [torch.zeros_like(p) for p in sim.model.parameters()],
                "keep_ratio": 1.0} for c in sel]
    strat.aggregate(sim, updates)
    for a, b in zip(w0, sim.model.parameters()):
        assert torch.equal(a, b)
    for c in sel:
        arm = strat.arms[c]
        assert arm["count"] == 1 and arm["time_stamp"] == 1
        assert c not in strat.unexplored
        assert abs(arm["reward"] - strat._pending.get(c, arm["reward"])) < 1e-12 and arm["reward"] > 0
    for c in sel:
        p = sim.profiles[c]
        exp = (sim.compute_seconds_for(c) + sim.comm_seconds(sim.dense_bytes, p.bw_down_mb)
               + sim.comm_seconds(sim.dense_bytes, p.bw_up_mb))
        assert abs(strat._dur[c] - exp) < 1e-9, (c, strat._dur[c], exp)


def test_oort_run():
    with tempfile.TemporaryDirectory() as td:
        sim = _sim(rounds=60, num_clients=20, per_round=4, synthetic_n=400, out_dir=td,
                   out_name="oort_test", proxy_samples=8)
        sim.run()
        strat = sim.strategy
        rows = sim.history[1:]
        assert len(rows) == 60
        assert all(r["n_selected"] == 4 for r in rows)
        assert all(0.0 <= r["test_acc"] <= 1.0 for r in rows)
        # dense payloads: keep == 1, no compression, no error feedback
        assert all(r["avg_keep"] == 1.0 for r in rows)
        assert all(r["bytes_up"] == 4 * sim.dense_bytes for r in rows)
        # guided exploration reaches every client at least once within 60 rounds
        assert len(strat.unexplored) == 0
        assert all(strat.arms[c]["count"] >= 1 for c in range(20))
        assert all(strat.arms[c]["reward"] > 0 for c in strat.arms)
        # exploration decays geometrically by 0.98 per post-warm-up round, clamped at 0.2
        # (round 1 is the random warm-up; 59 decays over rounds 2..60)
        exp_expl = max(0.9 * 0.98 ** 59, 0.2)
        assert abs(strat.exploration - exp_expl) < 1e-12, strat.exploration
        # pacer threshold stays on the percentile grid inside [delta, 100]
        assert strat.round_threshold % strat.pacer_delta == 0
        assert strat.pacer_delta <= strat.round_threshold <= 100.0
        assert os.path.isfile(os.path.join(td, "oort_test", "history.csv"))


if __name__ == "__main__":
    tests = [test_oort_utility_and_feedback, test_oort_run]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("ALL OORT TESTS OK")
