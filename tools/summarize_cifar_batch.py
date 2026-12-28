"""Summarize + integrity-check a CIFAR-10 batch (generic: prefix, alpha, seeds, rounds, eval_every).

Examples:
    python tools/summarize_cifar_batch.py --prefix cifar_v2 --alpha 0.1
    python tools/summarize_cifar_batch.py --prefix cifar --alpha 0.5 --time-points 300,600,1200,2400
"""
import argparse
import csv
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_STRATS = ["fedavg", "fedprox", "stc", "poc", "deadline"]


def ms(v):
    return f"{st.mean(v):.4f}±{st.stdev(v):.4f}" if len(v) > 1 else f"{st.mean(v):.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    p.add_argument("--prefix", default="cifar")
    p.add_argument("--alpha", default="0.1")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--strategies", default=",".join(ALL_STRATS))
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--time-points", default="300,600,1200,2400")
    args = p.parse_args()

    strategies = args.strategies.split(",")
    seeds = args.seeds.split(",")
    rounds = args.rounds
    nrows = rounds + 1
    exp_evals = list(range(0, rounds + 1, args.eval_every))
    Tpoints = [float(x) for x in args.time_points.split(",")]
    issues, agg = [], {}

    for s in strategies:
        for sd in seeds:
            tag = f"{s}_s{sd}"
            path = os.path.join(args.results_root, f"{args.prefix}_{s}_a{args.alpha}_s{sd}", "history.csv")
            if not os.path.exists(path):
                issues.append(f"{tag}: MISSING history.csv")
                continue
            with open(path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != nrows:
                issues.append(f"{tag} rows={len(rows)} (expected {nrows})")
                continue
            if [int(r["round"]) for r in rows] != list(range(nrows)):
                issues.append(f"{tag} round sequence bad")
            w = [float(r["wall_time_s"]) for r in rows]
            if any(b <= a for a, b in zip(w, w[1:])):
                issues.append(f"{tag} wall not strictly increasing")
            evals = [r for r in rows if r["test_acc"] not in ("", None)]
            if [int(r["round"]) for r in evals] != exp_evals:
                issues.append(f"{tag} eval rounds bad ({len(evals)} evals)")
            if any(r["test_loss"] == "" or float(r["test_loss"]) != float(r["test_loss"]) for r in evals):
                issues.append(f"{tag} NaN/empty loss")
            if not evals:
                continue

            def acc_at_T(T):
                last = evals[0]
                for r in evals:
                    if float(r["wall_time_s"]) <= T:
                        last = r
                return float(last["test_acc"]), w[-1] < T

            by_round = {int(r["round"]): float(r["test_acc"]) for r in evals}
            fb = sum(int(r["fallback"]) for r in rows if r["fallback"] not in ("", None))
            ob = max([float(r["over_budget_s"]) for r in rows if r["over_budget_s"] not in ("", None)] or [0.0])
            feas = [float(r["feasible_n"]) for r in rows if r["feasible_n"] not in ("", None)]
            keep = [float(r["avg_keep"]) for r in rows if r["avg_keep"] not in ("", None)]
            aT = {T: acc_at_T(T) for T in Tpoints}
            agg.setdefault(s, []).append(dict(
                seed=sd, final=float(evals[-1]["test_acc"]), loss=float(evals[-1]["test_loss"]),
                r50=by_round.get(50), r100=by_round.get(100), r150=by_round.get(150),
                wall=w[-1], mean_rt=st.mean(float(r["round_time_s"]) for r in rows[1:]),
                n_sel=st.mean(float(r["n_selected"]) for r in rows[1:]),
                fb=fb, ob=ob, feas_min=min(feas) if feas else None,
                feas_mean=st.mean(feas) if feas else None, keep_mean=st.mean(keep) if keep else None,
                aT={T: v[0] for T, v in aT.items()}, cens={T: v[1] for T, v in aT.items()},
            ))

    print(f"batch {args.prefix}_a{args.alpha}: INTEGRITY:",
          "all runs OK" if not issues else f"{len(issues)} issue(s): " + "; ".join(issues))
    if not agg:
        return
    print("\nstrategy | R50 | R100 | R150 | R{rounds} (final) | sim wall at R{rounds} (s) | mean sim round (s) | mean n_selected".replace("{rounds}", str(rounds)))
    for s in strategies:
        A = agg.get(s, [])
        if not A:
            continue
        f = lambda k: ms([a[k] for a in A if a[k] is not None])
        print(f"{s:9s} | {f('r50')} | {f('r100')} | {f('r150')} | {f('final')} | {f('wall')} | {f('mean_rt')} | {f('n_sel')}")

    print("\nstrategy | " + " | ".join(f"acc@T{int(T)}" for T in Tpoints) + "   (simulated seconds, last eval <= T; 'ended k/n' = right-censored)")
    for s in strategies:
        A = agg.get(s, [])
        if not A:
            continue
        parts = []
        for T in Tpoints:
            v = [a["aT"][T] for a in A]
            c = sum(1 for a in A if a["cens"][T])
            parts.append(ms(v) + (f" (ended {c}/{len(A)})" if c else ""))
        print(f"{s:9s} | " + " | ".join(parts))

    print("\nper-run detail:")
    for s in strategies:
        for a in agg.get(s, []):
            fm = "" if a["feas_mean"] is None else f"{a['feas_mean']:.1f}/{a['feas_min']:.0f}"
            km = "" if a["keep_mean"] is None else f"{a['keep_mean']:.3f}"
            print(f"  {s:9s} s{a['seed']}: final={a['final']:.4f} loss={a['loss']:.3f} r100={a['r100']} "
                  f"sim_wall={a['wall']:.0f}s round={a['mean_rt']:.2f}s fallback={a['fb']} over={a['ob']:.2f} "
                  f"feas(mean/min)={fm} keep={km} n_sel={a['n_sel']:.2f}")


if __name__ == "__main__":
    main()
