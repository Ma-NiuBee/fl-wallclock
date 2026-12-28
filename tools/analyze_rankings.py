"""Compare strategy rankings under a ROUND budget vs a WALL-CLOCK budget.

For every run under --results-root: best test accuracy reached within round_budget rounds and
within time_budget_s seconds (averaged over seeds). Reports Kendall's tau between the two
rankings of strategies and lists rank reversals.

Conventions: round-budget accuracy = max test_acc over rows with round <= round_budget;
time-budget accuracy = max test_acc over eval rows with wall_time_s <= time_budget_s
(step convention: only checkpoints already reached count; a run that ends before the
budget is right-censored and contributes its final accuracy / is reported as such).
A3 will use >=5 paired seeds, bootstrap CIs and pre-registered budgets instead of
pooling seeds; this script is kept as the exploratory tool.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

from scipy.stats import kendalltau


def load_runs(root):
    runs = []
    for d in sorted(os.listdir(root)):
        rd = os.path.join(root, d)
        if not os.path.isfile(os.path.join(rd, "config.json")):
            continue
        with open(os.path.join(rd, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        rows = []
        with open(os.path.join(rd, "history.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("test_acc", "") != "":
                    rows.append((int(r["round"]), float(r["wall_time_s"]), float(r["test_acc"])))
        runs.append((d, cfg, rows))
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results")
    p.add_argument("--dataset", default="")
    p.add_argument("--alpha", type=float, default=-1.0)
    p.add_argument("--round-budget", type=int, default=100)
    p.add_argument("--time-budget-s", type=float, default=3600.0)
    args = p.parse_args()

    runs = load_runs(args.results_root)
    runs = [x for x in runs if (not args.dataset or x[1]["dataset"] == args.dataset)]
    runs = [x for x in runs if (args.alpha < 0 or abs(x[1]["alpha"] - args.alpha) < 1e-9)]

    by_round, by_time = defaultdict(list), defaultdict(list)
    for name, cfg, rows in runs:
        s = cfg["strategy"]
        best_r = max([a for r, _, a in rows if r <= args.round_budget], default=float("nan"))
        best_t = max([a for _, t, a in rows if t <= args.time_budget_s], default=float("nan"))
        by_round[s].append(best_r)
        by_time[s].append(best_t)

    if len(by_round) < 2:
        print("need at least 2 strategies; found:", sorted(by_round))
        return
    strategies = sorted(by_round)
    acc_r = {s: sum(v) / len(v) for s, v in by_round.items()}
    acc_t = {s: sum(v) / len(v) for s, v in by_time.items()}
    print(f"runs={len(runs)} strategies={strategies}")
    print(f"{'strategy':>10} | {'acc@round<=%d' % args.round_budget:>16} | {'acc@time<=%gs' % args.time_budget_s:>18}")
    for s in strategies:
        print(f"{s:>10} | {acc_r[s]:>16.4f} | {acc_t[s]:>18.4f}")
    order_r = sorted(strategies, key=lambda s: -acc_r[s])
    order_t = sorted(strategies, key=lambda s: -acc_t[s])
    tau, pval = kendalltau([acc_r[s] for s in strategies], [acc_t[s] for s in strategies])
    print("ranking by rounds :", " > ".join(order_r))
    print("ranking by time   :", " > ".join(order_t))
    print(f"Kendall tau = {tau:.3f} (p={pval:.3f})")
    rev = [s for s in strategies if order_r.index(s) != order_t.index(s)]
    print("strategies whose rank changed:", rev if rev else "none")


if __name__ == "__main__":
    main()
