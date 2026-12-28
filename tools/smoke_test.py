"""Tiny end-to-end check on synthetic data: every strategy runs, logs and produces a CSV."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fedsim.simulator import Config, Simulator


def main():
    base = dict(dataset="synthetic", num_clients=12, per_round=3, rounds=4, epochs=1,
                lr=0.05, batch_size=16, eval_every=1, synthetic_n=600, synthetic_test=120,
                proxy_samples=16, out_dir=os.path.join(ROOT, "results_smoke"), data_dir=os.path.join(ROOT, "data"))
    runs = [
        dict(strategy="fedavg", alpha=0.5),
        dict(strategy="fedprox", alpha=0.5, mu=0.01),
        dict(strategy="stc", alpha=0.5, keep_ratio=0.1),
        dict(strategy="poc", alpha=0.5, poc_candidates=6),
        dict(strategy="deadline", alpha=0.5, time_budget=2.0),
        dict(strategy="deadline", alpha=0.5, time_budget=0.0, keep_ratio=0.05),
    ]
    for over in runs:
        kw = dict(base)
        kw.update(over)
        sim = Simulator(Config(**kw))
        d = sim.run()
        assert os.path.isfile(os.path.join(d, "history.csv")), d
        assert len(sim.history) == kw["rounds"] + 1
        assert all(0.0 <= row["test_acc"] <= 1.0 for row in sim.history[1:])
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
