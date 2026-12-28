# -*- coding: utf-8 -*-
"""Summarize the REAL wall-clock sanity runs (ADDITIVE, 2026-12-25).

Reads results_sanity/sanity_fmnist_<strategy>_a<alpha>_s<seed>/{timing_summary.json,timing.csv}
Writes outputs/sanity_analysis/Sanity_真实墙钟对照.md and .csv + prints the summary.
"""
import argparse
import csv
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATS = ["fedavg", "stc", "deadline"]


def agg(vals, fmt="{:.4f}"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return (fmt + "±" + fmt).format(st.mean(vals), st.stdev(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results_sanity"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "outputs", "sanity_analysis"))
    ap.add_argument("--alpha", default="0.1")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    lines = []
    p = lines.append
    cal_path = os.path.join(args.root, "calibration.json")
    cal = json.load(open(cal_path, encoding="utf-8")) if os.path.isfile(cal_path) else {}
    p("==== REAL wall-clock sanity summary (FashionMNIST, alpha=%s, seeds %s) ====" % (args.alpha, args.seeds))
    if cal:
        p("measured t_ref (seconds/sample, 10 concurrent single-thread workers): %.6g ; calibration: %s" %
          (cal.get("t_ref", float("nan")), json.dumps(cal.get("calibration", {}), ensure_ascii=False)))
    p("")
    p("strategy | seeds | real round mean (s) | pred round mean (s) | mean abs rel err | median abs rel err | p95 abs rel err | pearson r (round-level) | real total (s) | pred total (s) | rounds real>pred | final acc")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for s in STRATS:
        ss, tcs = [], []
        for sd in seeds:
            d = os.path.join(args.root, f"sanity_fmnist_{s}_a{args.alpha}_s{sd}")
            f = os.path.join(d, "timing_summary.json")
            if not os.path.isfile(f):
                continue
            ss.append(json.load(open(f, encoding="utf-8")))
            tc = os.path.join(d, "timing.csv")
            if os.path.isfile(tc):
                with open(tc, newline="", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        r["strategy"] = s
                        tcs.append(r)
        if not ss:
            p(f"| {s} | 0 | n/a |")
            continue
        g = lambda k: [x[k] for x in ss]
        rr = [float(x["real_round_s"]) for x in tcs]
        pp = [float(x["pred_round_s"]) for x in tcs]
        ae = [abs(float(x["rel_err"])) for x in tcs]
        p(f"| {s} | {len(ss)} | {agg(g('real_round_mean_s'), '{:.3f}')} | {agg(g('pred_round_mean_s'), '{:.3f}')} | "
          f"{agg(g('abs_rel_err_mean'), '{:.2%}')} | {agg(g('abs_rel_err_median'), '{:.2%}')} | "
          f"{agg(g('abs_rel_err_p95'), '{:.2%}')} | {agg(g('pearson_r'), '{:.3f}')} | {agg(g('real_wall_total_s'), '{:.1f}')} | "
          f"{agg(g('pred_wall_total_s'), '{:.1f}')} | {agg(g('rounds_real_gt_pred'), '{:.0f}')} | {agg(g('final_acc'), '{:.4f}')} |")
    # round-level pooled stats (all seeds of a strategy)
    p("")
    p("round-level pooled (all seeds of the strategy):")
    p("strategy | n rounds | mean real (s) | mean pred (s) | mean signed rel err | mean abs rel err | median abs rel err | p95 abs rel err | max abs rel err")
    for s in STRATS:
        tc = os.path.join(args.root, "timing.csv")
        vals = []
        for sd in seeds:
            f = os.path.join(args.root, f"sanity_fmnist_{s}_a{args.alpha}_s{sd}", "timing.csv")
            if os.path.isfile(f):
                with open(f, newline="", encoding="utf-8") as fh:
                    vals += list(csv.DictReader(fh))
        if not vals:
            continue
        rr = [float(v["real_round_s"]) for v in vals]
        pp = [float(v["pred_round_s"]) for v in vals]
        rel = [(a - b) / b for a, b in zip(rr, pp)]
        ab = sorted(abs(x) for x in rel)
        p(f"| {s} | {len(vals)} | {st.mean(rr):.3f} | {st.mean(pp):.3f} | {st.mean(rel):+.2%} | {st.mean(ab):.2%} | "
          f"{st.median(ab):.2%} | {ab[int(0.95 * (len(ab) - 1))]:.2%} | {max(ab):.2%} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "Sanity_真实墙钟对照.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
