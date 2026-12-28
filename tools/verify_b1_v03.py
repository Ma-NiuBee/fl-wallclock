# -*- coding: utf-8 -*-
"""B1 (v0.3) verification: 10 DeadlineFed FMNIST runs to 900 rounds + 1 Oort run to 480 rounds.

Outputs  results_v03\\v03_*  against  results\\a3_fmnist_deadline_a{alpha}_s{seed}  and  results\\oort_fmnist_a0.1_s1

Checks
  1. 11 dirs, history.csv present, row counts (901 / 481 data rows, rounds contiguous 0..R).
  2. config.json: every shared protocol field equal to the original run except the intended ones
     (rounds, out_dir, out_name; new fields recorded explicitly: eval_rng_neutral=0, ablation=main, ablation_q=0.25).
  3. Prefix: rounds 1..400 (and round 0) equal field-by-field (all 15 columns, parsed values) to the original history.
  4. Final wall-clock of every run > 2400 s (so the 2400 s cell is no longer censored).
  5. Diagnostics over rounds 1..900: over_budget_s == 0, fallback == 0, round_time_s <= time_budget, feasible_n == n_selected.
"""
import csv
import json
import os
import sys

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
NEW = os.path.join(ROOT, "results_v03")
OLD = os.path.join(ROOT, "results")
OUTDIR = os.path.join(ROOT, "outputs", "verification")

PREFIX_R = 400
runs = []
for al in ("0.1", "0.5"):
    for sd in range(5):
        runs.append(("v03_a3_fmnist_deadline_a%s_s%d_r900" % (al, sd),
                     "a3_fmnist_deadline_a%s_s%d" % (al, sd), 900, 3.0))
runs.append(("v03_oort_fmnist_a0.1_s1_r480", "oort_fmnist_a0.1_s1", 480, 0.0))

INTENTIONAL_CFG_DIFF = {"rounds", "out_dir", "out_name", "eval_rng_neutral", "ablation", "ablation_q"}
# protocol fields that MUST be equal
def load_hist(p):
    with open(p, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = [dict(zip(hdr, r)) for r in rd if r]
    return hdr, rows

def eq(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except Exception:
        return a == b

summary = []
ok_all = True
for new_name, old_name, nrounds, budget in runs:
    nd = os.path.join(NEW, new_name)
    od = os.path.join(OLD, old_name)
    msgs = []
    hn, rn = load_hist(os.path.join(nd, "history.csv"))
    ho, ro = load_hist(os.path.join(od, "history.csv"))
    # 1 rows
    if hn != ho:
        msgs.append("HEADER DIFF")
    exp_rows = nrounds + 1
    if len(rn) != exp_rows:
        msgs.append("row count %d != %d" % (len(rn), exp_rows))
    rds = [int(float(r["round"])) for r in rn]
    if rds != list(range(0, nrounds + 1)):
        msgs.append("rounds not contiguous")
    # 2 config
    ca = json.load(open(os.path.join(nd, "config.json"), encoding="utf-8"))
    cb = json.load(open(os.path.join(od, "config.json"), encoding="utf-8"))
    cfg_diffs = []
    for k in sorted(set(ca) | set(cb)):
        if ca.get(k) != cb.get(k):
            cfg_diffs.append(k)
            if k not in INTENTIONAL_CFG_DIFF:
                msgs.append("UNEXPECTED cfg diff: %s %r -> %r" % (k, cb.get(k), ca.get(k)))
    if ca.get("eval_rng_neutral") != 0:
        msgs.append("eval_rng_neutral != 0")
    if ca.get("ablation") != "main":
        msgs.append("ablation != main")
    # 3 prefix rounds 0..400 (all rows present in the original)
    npref = len(ro)
    diffs = []
    for i in range(npref):
        for c in ho:
            if not eq(rn[i][c], ro[i][c]):
                diffs.append((i, c, ro[i][c], rn[i][c]))
    if diffs:
        msgs.append("prefix diffs: %d (first %r)" % (len(diffs), diffs[0]))
    pref_ok = (len(diffs) == 0 and npref == PREFIX_R + 1)
    # 4 final wall
    last = rn[-1]
    wall_end = float(last["wall_time_s"])
    if wall_end <= 2400.0:
        msgs.append("final wall %.3f <= 2400" % wall_end)
    # first round crossing 2400
    cross = next((int(float(r["round"])) for r in rn if float(r["wall_time_s"]) >= 2400.0), None)
    # 5 diagnostics rounds 1..nrounds
    body = rn[1:]
    K = int(float(ca.get("per_round", 10)))
    if budget > 0:
        max_over = max(float(r["over_budget_s"]) for r in body)
        fb = sum(int(float(r["fallback"])) for r in body)
        nsel_diff = sum(1 for r in body if int(float(r["n_selected"])) != min(K, int(float(r["feasible_n"]))))
        fmin = min(int(float(r["feasible_n"])) for r in body)
        if max_over != 0.0:
            msgs.append("over_budget max %r" % max_over)
        if fb != 0:
            msgs.append("fallback sum %d" % fb)
        if nsel_diff:
            msgs.append("n_selected != min(K, feasible_n) in %d rounds" % nsel_diff)
    else:
        max_over = fb = nsel_diff = "n/a"
        fmin = "n/a"
    max_rt = max(float(r["round_time_s"]) for r in body)
    if budget > 0 and max_rt > budget + 1e-9:
        msgs.append("max round_time %.6f > budget" % max_rt)
    status = "OK" if not msgs else "FAIL: " + "; ".join(msgs)
    if msgs:
        ok_all = False
    print("%-40s %s | rows=%d wall_end=%.1f cross2400=r%s max_over=%s fb=%s nsel_diff=%s feasible_n_min=%s max_rt=%.4f nsel_min=%d prefix=%s (rounds 0..%d, %d rows, %d diffs)" % (
        new_name, status, len(rn), wall_end, cross, max_over, fb, nsel_diff, fmin, max_rt,
        min(int(float(r["n_selected"])) for r in body),
        "PASS" if pref_ok else "FAIL", npref - 1, npref, len(diffs)))
    print("   cfg_diffs:", cfg_diffs)
    summary.append(dict(new=new_name, old=old_name, status=status, rows=len(rn), wall_end=wall_end,
                        first_round_ge_2400=cross, max_over_budget=max_over, fallback_sum=fb,
                        nsel_ne_minK_feasible=nsel_diff, feasible_n_min=fmin, nsel_min=min(int(float(r["n_selected"])) for r in body), max_round_time=max_rt,
                        prefix_rows_compared=npref, prefix_diffs=len(diffs), prefix_ok=pref_ok,
                        acc_round_400=float(rn[400]["test_acc"]), acc_final=float(last["test_acc"]),
                        acc_2400_step=float([r for r in rn if float(r["wall_time_s"]) <= 2400.0][-1]["test_acc"])))

os.makedirs(OUTDIR, exist_ok=True)
with open(os.path.join(OUTDIR, "verify_b1_v03_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
print("ALL B1 CHECKS PASSED" if ok_all else "B1 CHECKS FAILED")
sys.exit(0 if ok_all else 1)
