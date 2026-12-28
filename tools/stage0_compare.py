"""Stage 0 audit: compare eval_every=1 vs eval_every=5 runs (same seed/config).

For each strategy (fedavg, deadline) and each round:
  * modelling columns (wall_time_s, round_time_s, bytes_up, bytes_down, n_selected,
    avg_keep, feasible_n, fallback, over_budget_s, sel_*) must be numerically identical;
  * evaluation columns (test_loss, test_acc) must be identical at every round where
    BOTH runs evaluated (i.e. every 5th round and the final round).
Exit code 0 = PASS, 1 = FAIL.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results_stage0")
EVAL_COLS = {"test_loss", "test_acc"}
EPS = 1e-9


def load(name):
    path = os.path.join(BASE, name, "history.csv")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b):
    a, b = (a or "").strip(), (b or "").strip()
    if a == b:
        return True
    if a == "" or b == "":
        return False
    try:
        return abs(float(a) - float(b)) <= EPS * max(1.0, abs(float(a)), abs(float(b)))
    except ValueError:
        return False


def compare(strategy):
    r1 = load(f"stage0_{strategy}_ev1")
    r5 = load(f"stage0_{strategy}_ev5")
    ok = True
    if len(r1) != len(r5):
        print(f"[{strategy}] row count mismatch: {len(r1)} vs {len(r5)}")
        return False
    cols = [c for c in r1[0].keys() if c not in EVAL_COLS]
    for i, (a, b) in enumerate(zip(r1, r5)):
        for c in cols:
            if not close(a.get(c), b.get(c)):
                ok = False
                print(f"[{strategy}] round {i}: column {c} differs: ev1={a.get(c)!r} ev5={b.get(c)!r}")
        for c in EVAL_COLS:
            if a.get(c, "") and b.get(c, ""):
                if not close(a.get(c), b.get(c)):
                    ok = False
                    print(f"[{strategy}] round {i}: eval column {c} differs: ev1={a.get(c)!r} ev5={b.get(c)!r}")
    n_eval_both = sum(1 for a, b in zip(r1, r5) if a.get("test_acc") and b.get("test_acc"))
    n_eval_ev1 = sum(1 for a in r1 if a.get("test_acc"))
    n_eval_ev5 = sum(1 for b in r5 if b.get("test_acc"))
    print(f"[{strategy}] rounds={len(r1) - 1} identical-model-cols={ok} "
          f"ev1 evals={n_eval_ev1} ev5 evals={n_eval_ev5} common evals={n_eval_both}")
    # also report that ev1 has no eval missing at shared checkpoints, and wall time at final round
    last = r1[-1]
    print(f"[{strategy}] final round wall_time_s ev1={last['wall_time_s']} ev5={r5[-1]['wall_time_s']} "
          f"final test_acc ev1={last['test_acc']} ev5={r5[-1]['test_acc']}")
    return ok


def main():
    results = [compare(s) for s in ("fedavg", "deadline")]
    print("STAGE0:", "PASS" if all(results) else "FAIL")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
