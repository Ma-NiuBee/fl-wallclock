"""Summarize + integrity-check the CIFAR-10 first batch (cifar_*_a0.1_s*)."""
import csv
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STRATEGIES = ["fedavg", "fedprox", "stc", "poc", "deadline"]
SEEDS = ["0", "1", "2"]


def load(strategy, seed):
    path = os.path.join(ROOT, f"cifar_{strategy}_a0.1_s{seed}", "history.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ms(v):
    return f"{st.mean(v):.4f}±{st.stdev(v):.4f}" if len(v) > 1 else f"{st.mean(v):.4f}"


def main():
    issues = []
    agg = {}
    for s in STRATEGIES:
        for sd in SEEDS:
            rows = load(s, sd)
            tag = f"{s}_s{sd}"
            if len(rows) != 201:
                issues.append(f"{tag} rows={len(rows)}")
            if [int(r["round"]) for r in rows] != list(range(201)):
                issues.append(f"{tag} round sequence bad")
            w = [float(r["wall_time_s"]) for r in rows]
            if any(b <= a for a, b in zip(w, w[1:])):
                issues.append(f"{tag} wall not strictly increasing")
            evals = [r for r in rows if r["test_acc"] != ""]
            if [int(r["round"]) for r in evals] != list(range(0, 201, 5)):
                issues.append(f"{tag} eval rounds bad ({len(evals)})")
            if any(r["test_loss"] == "" or float(r["test_loss"]) != float(r["test_loss"]) for r in evals):
                issues.append(f"{tag} NaN/empty loss")
            by_round = {int(r["round"]): float(r["test_acc"]) for r in evals}
            fin = evals[-1]

            def acc_at_T(T):
                last = evals[0]
                for r in evals:
                    if float(r["wall_time_s"]) <= T:
                        last = r
                return float(last["test_acc"]), w[-1] < T  # censored if run ended before T

            fb = sum(int(r["fallback"]) for r in rows if r["fallback"] not in ("", None))
            ob = max([float(r["over_budget_s"]) for r in rows if r["over_budget_s"] not in ("", None)] or [0.0])
            feas = [float(r["feasible_n"]) for r in rows if r["feasible_n"] not in ("", None)]
            keep = [float(r["avg_keep"]) for r in rows if r["avg_keep"] not in ("", None)]
            aT = {T: acc_at_T(T) for T in (300, 600, 1200, 2400)}
            agg.setdefault(s, []).append(dict(
                seed=sd, final=float(fin["test_acc"]), loss=float(fin["test_loss"]),
                r50=by_round[50], r100=by_round[100], r150=by_round[150],
                wall200=w[-1], mean_rt=st.mean(float(r["round_time_s"]) for r in rows[1:]),
                fb=fb, ob=ob, feas_min=min(feas) if feas else None,
                feas_mean=st.mean(feas) if feas else None, keep_mean=st.mean(keep) if keep else None,
                aT={T: v[0] for T, v in aT.items()}, cens={T: v[1] for T, v in aT.items()},
            ))

    print("INTEGRITY:", "all 15 runs OK" if not issues else issues)
    print("\nstrategy | R50 | R100 | R150 | R200 (final) | sim wall at R200 (s) | mean sim round (s)")
    for s in STRATEGIES:
        A = agg[s]
        print(f"{s:9s} | {ms([a['r50'] for a in A])} | {ms([a['r100'] for a in A])} | {ms([a['r150'] for a in A])} | "
              f"{ms([a['final'] for a in A])} | {ms([a['wall200'] for a in A])} | {ms([a['mean_rt'] for a in A])}")
    print("\nstrategy | acc@T300 | acc@T600 | acc@T1200 | acc@T2400 (simulated seconds, last eval <= T; *=run already ended)")
    for s in STRATEGIES:
        A = agg[s]
        parts = []
        for T in (300, 600, 1200, 2400):
            v = [a["aT"][T] for a in A]
            c = sum(1 for a in A if a["cens"][T])
            parts.append(f"{ms(v)}" + (" (ended " + str(c) + "/3)" if c else ""))
        print(f"{s:9s} | " + " | ".join(parts))
    print("\nper-run detail:")
    for s in STRATEGIES:
        for a in agg[s]:
            fm = "" if a["feas_mean"] is None else f"{a['feas_mean']:.1f}/{a['feas_min']:.0f}"
            km = "" if a["keep_mean"] is None else f"{a['keep_mean']:.3f}"
            print(f"  {s:9s} s{a['seed']}: final={a['final']:.4f} loss={a['loss']:.3f} r100={a['r100']:.4f} "
                  f"sim_wall={a['wall200']:.0f}s round={a['mean_rt']:.2f}s fallback={a['fb']} over={a['ob']:.2f} "
                  f"feas(mean/min)={fm} keep={km}")


if __name__ == "__main__":
    main()
