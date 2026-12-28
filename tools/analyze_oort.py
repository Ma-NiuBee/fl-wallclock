# -*- coding: utf-8 -*-
"""Compare the ADDITIVE Oort-style baseline (2026-12-25) against the A3 strategies
on FashionMNIST, using the SAME seeds 0,1,2 and the SAME simulated wall-clock convention.

Reads:
  results/a3_fmnist_<strategy>_a<alpha>_s<seed>/history.csv   (fedavg/fedprox/stc/poc/deadline)
  results/oort_fmnist_a<alpha>_s<seed>/history.csv            (oort; dense, FedAvg aggregation)
Writes to --out-dir (default outputs/oort_analysis):
  - Oort_对比汇总.md / .csv

Conventions (same as tools/summarize_a4.py / tools/analyze_a3.py):
  acc@T   : test_acc of the last logged round with wall_time_s <= T (step convention);
  best@T  : max test_acc among logged rounds with wall_time_s <= T;
  censored: run ended (400 rounds) before T -> the value is the last point, no extrapolation.
  All wall-clock values are SIMULATED seconds (same formula for all strategies).
"""
import argparse
import csv
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATS = ["fedavg", "fedprox", "stc", "poc", "deadline", "oort"]
SEEDS = [0, 1, 2]
ALPHAS = ["0.1", "0.5"]
TIMES = [300, 600, 1200, 2400]


def load(res_root, name):
    path = os.path.join(res_root, name, "history.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("round", "") != "" and r.get("test_acc", "") != ""]
    out = []
    for r in rows:
        out.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
    return out


def acc_at(rows, t, mode="last"):
    sel = [r for r in rows if r["wall_time_s"] <= t]
    if not sel:
        return None
    if mode == "max":
        return max(r["test_acc"] for r in sel)
    return sel[-1]["test_acc"]


def metrics(rows):
    data = [r for r in rows if r["round"] >= 1]
    wall_end = rows[-1]["wall_time_s"]
    m = {
        "final": rows[-1]["test_acc"],
        "wall_end": wall_end,
        "round_mean": st.mean(r["round_time_s"] for r in data),
        "round_median": st.median(r["round_time_s"] for r in data),
        "nsel": st.mean(r["n_selected"] for r in data),
        "keep": st.mean(r["avg_keep"] for r in data),
        "up_bytes_mean": st.mean(r["bytes_up"] for r in data),
        "slow_frac": st.mean(r["sel_slow_frac"] for r in data if r.get("sel_slow_frac") is not None),
        "samples": st.mean(r["sel_mean_samples"] for r in data if r.get("sel_mean_samples") is not None),
        "n_rounds_to_2400": sum(1 for r in data if r["wall_time_s"] <= 2400),
    }
    for T in TIMES:
        m[f"acc@{T}"] = acc_at(rows, T, "last")
        m[f"best@{T}"] = acc_at(rows, T, "max")
        m[f"censored@{T}"] = int(wall_end < T)
    return m


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{st.mean(vals):.4f}±{st.stdev(vals):.4f}"


def run_name(strat, alpha, seed):
    if strat == "oort":
        return f"oort_fmnist_a{alpha}_s{seed}"
    return f"a3_fmnist_{strat}_a{alpha}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs", "oort_analysis"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    lines, rows_out = [], []
    p = lines.append

    p("==== Oort-style baseline vs A3 strategies, FashionMNIST, seeds 0-2, 400 rounds, eval_every=1 ====")
    p("All strategies: same simulator, same calibrated per_sample_time=0.000184 s/sample, same profiles (seed+777).")
    p("oort: guided selection (statistical utility = |B_i|*sqrt(mean proxy CE^2)), pacer W=20, alpha_straggler=2,")
    p("      exploration 0.9*0.98^t -> 0.2, dense payloads (keep=1), FedAvg aggregation. See strategies.py:OortStrategy.")
    p("acc@T: last logged round with wall<=T (step convention); best@T: max test_acc with wall<=T;")
    p("censored: number of seeds whose run (400 rounds) ended before T (their value is the last point, no extrapolation).")
    p("")

    for a in ALPHAS:
        runs = {}
        for s in STRATS:
            for sd in SEEDS:
                try:
                    runs[(s, sd)] = metrics(load(args.results_root, run_name(s, a, sd)))
                except FileNotFoundError:
                    runs[(s, sd)] = None
        missing = [k for k, v in runs.items() if v is None]
        p(f"## alpha = {a}   (missing runs: {len(missing)}{' ' + str(missing[:6]) if missing else ''})")
        p("| strategy | final R400 | acc@300 | acc@600 | acc@1200 | acc@2400 | wall@R400 (s) | round mean (s) | round median (s) | n_sel | keep | sel_slow% | sel_samples | up bytes/round | censored@2400 |")
        p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in STRATS:
            ms = [runs[(s, sd)] for sd in SEEDS if runs[(s, sd)]]
            if not ms:
                p(f"| {s} | n/a |")
                continue
            g = lambda k: [m[k] for m in ms]
            cens = sum(m["censored@2400"] for m in ms)
            p(f"| {s} | {agg(g('final'))} | {agg(g('acc@300'))} | {agg(g('acc@600'))} | {agg(g('acc@1200'))} | "
              f"{agg(g('acc@2400'))} | {agg(g('wall_end'))} | {agg(g('round_mean'))} | {agg(g('round_median'))} | "
              f"{agg(g('nsel'))} | {agg(g('keep'))} | {100 * st.mean(g('slow_frac')):.1f} | {agg(g('samples'))} | "
              f"{st.mean(g('up_bytes_mean')):.0f} | {cens}/{len(ms)} |")
            for sd in SEEDS:
                m = runs[(s, sd)]
                if m:
                    rows_out.append({"alpha": a, "strategy": s, "seed": sd, **m})
        p("")
        p("best@T (max test_acc reached by wall<=T):")
        p("| strategy | best@300 | best@600 | best@1200 | best@2400 |")
        p("|---|---|---|---|---|")
        for s in STRATS:
            ms = [runs[(s, sd)] for sd in SEEDS if runs[(s, sd)]]
            if not ms:
                continue
            p(f"| {s} | " + " | ".join(agg([m[f'best@{T}'] for m in ms]) for T in TIMES) + " |")
        p("")
        # paired differences vs each reference
        p("paired differences (same seed): strategy - reference, mean±std over 3 seeds")
        p("| strategy | ref | d final | d acc@300 | d acc@600 | d acc@1200 | d acc@2400 | d wall@R400 |")
        p("|---|---|---|---|---|---|---|---|")
        for ref in ("fedavg", "stc", "deadline"):
            for s in STRATS:
                if s == ref:
                    continue
                sub = [sd for sd in SEEDS if runs[(s, sd)] and runs[(ref, sd)]]
                if not sub:
                    continue
                d = lambda k: [runs[(s, sd)][k] - runs[(ref, sd)][k] for sd in sub]

                def f_(vals):
                    if len(vals) == 1:
                        return f"{vals[0]:+.4f}"
                    return f"{st.mean(vals):+.4f}±{st.stdev(vals):.4f}"
                p(f"| {s} | {ref} | {f_(d('final'))} | {f_(d('acc@300'))} | {f_(d('acc@600'))} | {f_(d('acc@1200'))} | {f_(d('acc@2400'))} | {f_(d('wall_end'))} |")
        p("")
        # ordering at R=100 and at wall-clock budgets
        p("mean ordering (best -> worst):")
        mr = {s: st.mean(runs[(s, sd)]["final"] for sd in SEEDS if runs[(s, sd)]) for s in STRATS if runs[(s, 0)]}
        p("  - final R400: " + " > ".join(sorted(mr, key=lambda s: -mr[s])))
        for T in TIMES:
            mt = {s: st.mean(runs[(s, sd)][f"acc@{T}"] for sd in SEEDS if runs[(s, sd)]) for s in STRATS if runs[(s, 0)]}
            p(f"  - acc@{T}: " + " > ".join(sorted(mt, key=lambda s: -mt[s])))
        p("")

    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "Oort_对比汇总.md"), "w", encoding="utf-8") as f:
        f.write(text)
    keys = ["alpha", "strategy", "seed", "final", "wall_end", "round_mean", "round_median", "nsel", "keep",
            "slow_frac", "samples", "up_bytes_mean"] + [f"acc@{T}" for T in TIMES] + [f"best@{T}" for T in TIMES] + [f"censored@{T}" for T in TIMES]
    with open(os.path.join(args.out_dir, "Oort_对比汇总.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(text)
    print("wrote", os.path.join(args.out_dir, "Oort_对比汇总.md"))


if __name__ == "__main__":
    main()
