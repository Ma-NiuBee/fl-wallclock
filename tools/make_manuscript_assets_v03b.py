# -*- coding: utf-8 -*-
"""v0.3b (B2 sync corrections, 2026-12-28): Regenerate manuscript Tables 1-4, Table S1 md and Fig. 2 / Fig. 3 from raw history.csv logs.
Based on make_manuscript_assets_v03.py; the ONLY corrections are the B2-sync items of the final
execution order (section 4):
  (a) Kendall tau: five-seed full precision; exact two-sided p by enumerating all 5! = 120
      method-label permutations (two-sided: |tau_perm| >= |tau_obs|).  scipy.stats.kendalltau's
      default p is kept in the checks file for reference only: at FMNIST alpha=0.5, T=2400 s it
      returns 0.4485 (SciPy auto) whereas the 120-permutation enumeration gives 0.6333.
  (b) Kendall tau 95% CI: exact paired-seed bootstrap -- all 5^5 = 3125 resample index vectors
      with replacement, the same index vector used for all five strategies and both axes
      (same-group indices), multinomial weights, percentile quantiles.  Under this exact
      distribution the alpha=0.5 intervals are [-0.8, 0.0] at T=300 s and [-0.8, +0.4] at
      T=2400 s (the former 10,000-draw Monte-Carlo run with rng [20261227, 5, T] gave -0.2 and
      +0.2 because the 97.5% quantile sits exactly on an atom boundary).
  (c) Sign test: ties dropped first (n = wins + losses); Table 3 caption states the tie case and
      the FMNIST alpha=0.5 STC cell at T=2400 s (3 wins, 1 tie, 1 loss -> two-sided p = 0.625);
      Delta_final is marked as not used in the main comparison (the main comparison is the
      common-coverage T=2400 s column).
All other numbers, tables and figures are identical to make_manuscript_assets_v03.py.
Original (2026-12-27) script kept; this copy writes a new directory (v03b).

Conventions (must match Manuscript Section 3.3):
  acc@R  = max test accuracy over rounds 1..R                       (best within round budget)
  acc@T  = test accuracy of the last logged round with wall <= T    (step convention, no interpolation)
  best@T = max test accuracy over rounds with wall <= T             (robustness only)
  censored at T : the run's final wall-clock time is < T
  TTT(x) = simulated wall-clock of the first round with test accuracy >= x
Means and sample standard deviations (ddof=1) are taken over seeds 0..4 (paired design).
Outputs: tables (markdown + LaTeX), fig2_kendall_tau.{png,pdf}, fig3_sweep_and_ablation.{png,pdf},
         recomputed_checks.json
"""
import os, csv, json, math, itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb
from scipy.stats import kendalltau

RES = Path(__file__).resolve().parent.parent / "results"
RES_V03 = Path(__file__).resolve().parent.parent / "results_v03"
OUT = Path(__file__).resolve().parent.parent / "manuscript_assets_v03b"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
TS = [300, 600, 1200, 2400]
RS = [50, 100, 200, 400]
STRATS5 = ["fedavg", "fedprox", "stc", "poc", "deadline"]
STRATS6 = ["fedavg", "fedprox", "stc", "poc", "deadline", "oort"]
PRETTY = {"fedavg": "FedAvg", "fedprox": "FedProx", "stc": "STC (top-$k$ + EF)",
          "poc": "PoC", "deadline": "DeadlineFed", "oort": "Oort-style (adapted)"}
PRETTY_MD = {"fedavg": "FedAvg", "fedprox": "FedProx", "stc": "STC (top-k + EF)",
             "poc": "PoC", "deadline": "DeadlineFed", "oort": "Oort-style (adapted)"}
TARGETS = {("FMNIST", 0.1): [0.80, 0.85], ("FMNIST", 0.5): [0.80, 0.85],
           ("CIFAR", 0.1): [0.25, 0.30], ("CIFAR", 0.5): [0.25, 0.30]}


def dirname(dataset, strategy, alpha, seed):
    a = {0.1: "0.1", 0.5: "0.5"}[alpha]
    if dataset == "FMNIST":
        if strategy == "oort":
            return f"oort_fmnist_a{a}_s{seed}"
        return f"a3_fmnist_{strategy}_a{a}_s{seed}"
    if strategy == "oort":
        return f"cifar_e3_oort_a{a}_s{seed}"
    return f"cifar_e1_{strategy}_a{a}_s{seed}"


def read_history(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc", "") == "":
                continue
            rows.append({"round": int(r["round"]), "wall": float(r["wall_time_s"]),
                         "rt": float(r["round_time_s"]), "acc": float(r["test_acc"])})
    return rows


def endpoints(rows):
    """rows: rounds >= 1 only, sorted by round."""
    ep = {}
    for R in RS:
        vals = [r["acc"] for r in rows if r["round"] <= R]
        ep[f"acc_R{R}"] = max(vals) if vals else float("nan")
    fw = rows[-1]["wall"]
    ep["final_wall"] = fw
    ep["final_acc"] = rows[-1]["acc"]
    for T in TS:
        sub = [r["acc"] for r in rows if r["wall"] <= T]
        ep[f"acc_T{T}"] = sub[-1] if sub else float("nan")
        ep[f"best_T{T}"] = max(sub) if sub else float("nan")
        ep[f"cens_{T}"] = int(fw < T)
    for x in (0.25, 0.30, 0.80, 0.85, 0.90, 0.70, 0.60):
        hit = next((r for r in rows if r["acc"] >= x), None)
        ep[f"ttt_{x}"] = hit["wall"] if hit else float("nan")
        ep[f"reach_{x}"] = int(hit is not None)
    return ep


def ms(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def load(dataset, strategy, alpha, cap=None):
    """v0.3 (B1): FMNIST DeadlineFed reads the 900-round runs in results_v03\\v03_a3_fmnist_deadline_*_r900;
    FMNIST Oort-style alpha=0.1 seed 1 reads the 480-round run in results_v03; all other runs stay in results\\."""
    out = {}
    for sd in SEEDS:
        p = RES / dirname(dataset, strategy, alpha, sd) / "history.csv"
        if dataset == "FMNIST" and strategy == "deadline":
            p = RES_V03 / ("v03_a3_fmnist_deadline_a%s_s%d_r900" % (alpha, sd)) / "history.csv"
        elif dataset == "FMNIST" and strategy == "oort" and alpha == 0.1 and sd == 1:
            p = RES_V03 / "v03_oort_fmnist_a0.1_s1_r480" / "history.csv"
        rows = [r for r in read_history(p) if r["round"] >= 1]
        ep = endpoints(rows)
        ep["rows"] = rows
        out[sd] = ep
    return out


def cell(m, s, nd=4):
    return f"{m:.{nd}f}±{s:.{nd}f}"


# ------------------------------------------------------------------ load main data
main = {}
for ds in ("FMNIST", "CIFAR"):
    for a in (0.1, 0.5):
        for st in STRATS6:
            main[(ds, a, st)] = load(ds, st, a)

checks = {}

# ------------------------------------------------------------------ Table 1: FMNIST acc@R (5 strategies)
t1 = {}
for a in (0.1, 0.5):
    for st in STRATS5:
        t1[(a, st)] = {}
        for R in RS:
            vals = [main[("FMNIST", a, st)][sd][f"acc_R{R}"] for sd in SEEDS]
            t1[(a, st)][R] = ms(vals)
checks["table1_accR100"] = {f"a{a}_{st}": cell(*t1[(a, st)][100]) for a in (0.1, 0.5) for st in STRATS5}

# ------------------------------------------------------------------ Table 2: acc@T (6 strategies)
t2 = {}
cens_notes = []
for ds in ("FMNIST", "CIFAR"):
    for a in (0.1, 0.5):
        for st in STRATS6:
            t2[(ds, a, st)] = {}
            for T in TS:
                vals = [main[(ds, a, st)][sd][f"acc_T{T}"] for sd in SEEDS]
                cens = sum(main[(ds, a, st)][sd][f"cens_{T}"] for sd in SEEDS)
                m, s = ms(vals)
                t2[(ds, a, st)][T] = (m, s, cens)
                if cens:
                    cens_notes.append((ds, a, st, T, cens))
checks["table2_spot"] = {
    "FMNIST_a0.1_deadline_300": cell(*t2[("FMNIST", 0.1, "deadline")][300][:2]),
    "FMNIST_a0.1_oort_2400": cell(*t2[("FMNIST", 0.1, "oort")][2400][:2]),
    "CIFAR_a0.1_deadline_300": cell(*t2[("CIFAR", 0.1, "deadline")][300][:2]),
}

# ------------------------------------------------------------------ Table 3: paired differences (baseline - DeadlineFed)
# v0.3b (B2 sync): exact two-sided sign test with ties dropped FIRST (n = wins + losses).
def _sign_p(w, l):
    n = w + l
    if n == 0:
        return float("nan")
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(0, k + 1)) / 2.0 ** n)


t3 = {}
t3_ties = {}
for ds in ("FMNIST", "CIFAR"):
    for a in (0.1, 0.5):
        for b in ["fedavg", "fedprox", "stc", "poc", "oort"]:
            row = {}
            for T in TS:
                d = [main[(ds, a, b)][sd][f"acc_T{T}"] - main[(ds, a, "deadline")][sd][f"acc_T{T}"] for sd in SEEDS]
                k = int(sum(1 for v in d if v > 0))
                row[T] = (float(np.mean(d)), float(np.std(d, ddof=1)), k)
                w = sum(1 for v in d if v > 0)
                t = sum(1 for v in d if v == 0.0)
                l = sum(1 for v in d if v < 0)
                t3_ties[(ds, a, b, T)] = {"win": w, "tie": t, "loss": l, "p": _sign_p(w, l)}
            dfin = [main[(ds, a, b)][sd]["final_acc"] - main[(ds, a, "deadline")][sd]["final_acc"] for sd in SEEDS]
            row["final"] = (float(np.mean(dfin)), float(np.std(dfin, ddof=1)), int(sum(1 for v in dfin if v > 0)))
            t3[(ds, a, b)] = row
checks["table3_spot"] = {
    "CIFAR_a0.5_stc_2400": t3[("CIFAR", 0.5, "stc")][2400],
    "FMNIST_a0.1_oort_300": t3[("FMNIST", 0.1, "oort")][300],
    "CIFAR_a0.5_oort_2400": t3[("CIFAR", 0.5, "oort")][2400],
}
checks["table3_ties"] = {f"{ds}_a{a}_{b}_T{T}": v for (ds, a, b, T), v in t3_ties.items() if v["tie"] > 0}
checks["table3_sign_test"] = ("exact two-sided sign test after dropping ties (n = wins + losses); "
                              "FMNIST a=0.5 STC T=2400: 3W/1T/1L -> p=0.625")

# ------------------------------------------------------------------ Table 4: TTT
t4 = {}
for ds in ("FMNIST", "CIFAR"):
    for a in (0.1, 0.5):
        tg = TARGETS[(ds, a)]
        for st in STRATS6:
            t4[(ds, a, st)] = {}
            for x in tg:
                vals = [main[(ds, a, st)][sd][f"ttt_{x}"] for sd in SEEDS]
                reach = sum(main[(ds, a, st)][sd][f"reach_{x}"] for sd in SEEDS)
                t4[(ds, a, st)][x] = (ms(vals), reach)
checks["table4_spot"] = {
    "FMNIST_a0.1_deadline_0.80": t4[("FMNIST", 0.1, "deadline")][0.80],
    "CIFAR_a0.1_deadline_0.30": t4[("CIFAR", 0.1, "deadline")][0.30],
    "CIFAR_a0.5_oort_0.30": t4[("CIFAR", 0.5, "oort")][0.30],
}

# ------------------------------------------------------------------ Fig. 2: Kendall tau vs T
# v0.3 correction (2026-12-27): computed from RAW history.csv, NOT from the old
# outputs\D3.2_tau表.csv.  That old table was produced with acc_T = max(...) (best@T),
# whereas the manuscript declares the step convention.  Old table/figure are OBSOLETE.
#   x-axis: best@R100 = max test_acc over rounds 1..100 (per seed)
#   y-axis: step acc@T = test_acc of the last row with wall_time_s <= T (per seed)
#   strategies: fedavg, fedprox, stc, poc, deadline (5; adapted Oort excluded)
#   each cell: strategy means over seeds 0..4, then Kendall tau + exact two-sided p
#   bootstrap 95% CI: paired-seed resampling (same resampled seed indices for all
#   strategies and both axes), 10,000 draws, per-cell RNG [20261227, alpha*10, T].
TAU_TS = [300, 600, 1200, 1800, 2400]
TAU_NBOOT = 10000
TAU_BOOT_SEED = 20261227
# v0.3 after B1: the old LEAD_TAU values (v0.2 400-round data) are superseded at T=1800/2400.
# v0.3b (2026-12-28, B2 sync): p by exact enumeration over the 5! = 120 method-label
# permutations and CI by exact paired-seed bootstrap over all 5^5 = 3125 resample index
# vectors; SciPy's auto p is kept for reference only (it differs at (0.5, 2400):
# 0.4485 vs 0.6333).
# Expected values (tau, p_enum, ci_lo, ci_hi) come from the independent recomputation
# (notes_b2\tau_exact_v03.json, 2026-12-28).
EXPECT_TAU_B1 = {
    (0.1, 300): (-0.4000, 0.4833, -1.0000, -0.2000), (0.1, 600): (-0.4000, 0.4833, -1.0000, -0.2000),
    (0.1, 1200): (-1.0000, 0.0167, -1.0000, 0.2000), (0.1, 1800): (0.0000, 1.0000, -0.4000, 0.2000),
    (0.1, 2400): (-0.4000, 0.4833, -1.0000, 0.2000),
    (0.5, 300): (-0.8000, 0.0833, -0.8000, 0.0000), (0.5, 600): (-0.2000, 0.8167, -0.8000, 0.2000),
    (0.5, 1200): (-1.0000, 0.0167, -1.0000, -0.2000), (0.5, 1800): (-0.4000, 0.4833, -0.6000, 0.0000),
    (0.5, 2400): (-0.3162, 0.6333, -0.8000, 0.4000)}

TAU_IDX_VECTORS = list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS)))   # 5^5 = 3125
TAU_LABEL_PERMS = list(itertools.permutations(range(len(STRATS5))))              # 5! = 120


def kendall_cell(a, T):
    """best@R100 vs step acc@T over the 5 round-budget strategies.

    Returns tau, p (exact two-sided enumeration over the 120 method-label permutations),
    p_scipy (scipy.stats.kendalltau default, reference only), and the exact paired-seed
    bootstrap 95% CI over all 5^5 resample index vectors (same index vector for all five
    strategies and both axes; percentile quantiles on the exact discrete distribution).
    """
    ar = np.array([[main[("FMNIST", a, st)][sd]["acc_R100"] for st in STRATS5] for sd in SEEDS])
    # step acc@T straight from the rows (endpoints() only stores T in TS; here T may be 1800)
    at = np.array([[[r["acc"] for r in main[("FMNIST", a, st)][sd]["rows"] if r["wall"] <= T][-1]
                    for st in STRATS5] for sd in SEEDS])
    x, y = ar.mean(0), at.mean(0)
    tau, p_scipy = kendalltau(x, y)
    taus_perm = np.array([kendalltau(x, y[list(pp)])[0] for pp in TAU_LABEL_PERMS])
    p_enum = float(np.mean(np.abs(taus_perm) >= abs(tau) - 1e-12))
    tb = np.array([kendalltau(ar[list(v)].mean(0), at[list(v)].mean(0))[0] for v in TAU_IDX_VECTORS])
    tb = tb[~np.isnan(tb)]
    vals, cnt = np.unique(np.round(tb, 12), return_counts=True)
    cnt = cnt / cnt.sum()
    cum = np.cumsum(cnt)
    lo = float(vals[np.searchsorted(cum, 0.025)])
    hi = float(vals[np.searchsorted(cum, 0.975)])
    return {"tau": float(tau), "p": p_enum, "p_scipy": float(p_scipy), "lo": lo, "hi": hi,
            "n_resamples": int(len(TAU_IDX_VECTORS)), "n_perm": len(TAU_LABEL_PERMS)}


tau = {}
for _a in (0.1, 0.5):
    for _T in TAU_TS:
        tau[(_a, _T)] = kendall_cell(_a, _T)
_tau_ok = all(abs(tau[k]["tau"] - EXPECT_TAU_B1[k][0]) < 5e-5 and abs(tau[k]["p"] - EXPECT_TAU_B1[k][1]) < 5e-5
              and abs(tau[k]["lo"] - EXPECT_TAU_B1[k][2]) < 5e-5 and abs(tau[k]["hi"] - EXPECT_TAU_B1[k][3]) < 5e-5
              for k in EXPECT_TAU_B1)
checks["fig2_tau_bestR100_vs_stepT"] = {
    f"a{_a}_T{_T}": {"tau": round(tau[(_a, _T)]["tau"], 4), "p": round(tau[(_a, _T)]["p"], 4),
                     "p_scipy_auto": round(tau[(_a, _T)]["p_scipy"], 4),
                     "ci_lo": round(tau[(_a, _T)]["lo"], 4), "ci_hi": round(tau[(_a, _T)]["hi"], 4),
                     "n_perm": tau[(_a, _T)]["n_perm"], "n_boot_resamples": tau[(_a, _T)]["n_resamples"]}
    for _a in (0.1, 0.5) for _T in TAU_TS}
checks["fig2_method"] = ("exact two-sided p over the 5! = 120 method-label permutations; exact paired-seed "
                         "bootstrap 95% CI over all 5^5 = 3125 paired resample index vectors (same indices for "
                         "all five strategies and both axes); five-seed full precision")
checks["fig2_tau_matches_b1_recompute"] = bool(_tau_ok)
assert _tau_ok, "Fig.2 Kendall tau does not match the independent B1 recomputation"


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
colors = {"0.1": "#1f77b4", "0.5": "#d62728"}
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
for a in (0.1, 0.5):
    Ts = [T for T in TAU_TS]
    ys = np.array([tau[(a, T)]["tau"] for T in Ts])
    lo = np.array([tau[(a, T)]["lo"] for T in Ts])
    hi = np.array([tau[(a, T)]["hi"] for T in Ts])
    ax.errorbar(Ts, ys, yerr=[ys - lo, hi - ys], marker="o", capsize=3, lw=1.8, color=colors[str(a)],
                label=fr"$\alpha = {a}$")
ax.axhline(0, color="k", lw=1, ls="--")
ax.set_xlabel("Wall-clock budget $T$ (s)")
ax.set_ylabel(r"Kendall's $\tau$ (best@$R{=}100$ vs step acc@$T$)")
ax.set_ylim(-1.15, 1.05)
ax.set_xlim(150, 2550)
ax.set_xticks(TAU_TS)
ax.set_title("(a) Kendall $\\tau$: best@$R{=}100$ vs step acc@$T$ (FMNIST, 5 strategies)", fontsize=10.5)
ax.legend(loc="lower right", frameon=True)
ax.text(0.02, 0.03, "error bars: exact paired-seed bootstrap 95% CI\n(all $5^5$ resamples; same indices for both axes)",
        transform=ax.transAxes, fontsize=8.5, va="bottom")
# right panel: bars of tau with exact two-sided permutation p (120 method-label permutations)
ax = axes[1]
w = 0.36
xs = np.arange(len(TAU_TS))
for i, a in enumerate((0.1, 0.5)):
    ys = [tau[(a, T)]["tau"] for T in TAU_TS]
    ax.bar(xs + (i - 0.5) * w, ys, width=w, color=colors[str(a)], label=fr"$\alpha={a}$")
    for x, T, yv in zip(xs, TAU_TS, ys):
        pv = tau[(a, T)]["p"]
        ax.text(x + (i - 0.5) * w, yv + (-0.07 if yv < 0 else 0.05), f"$p$={pv:.4f}", ha="center",
                va="top" if yv < 0 else "bottom", fontsize=7.4, rotation=90)
ax.axhline(0, color="k", lw=1)
ax.set_xticks(xs)
ax.set_xticklabels([str(T) for T in TAU_TS])
ax.set_xlabel("$T$ (s)")
ax.set_ylabel(r"Kendall's $\tau$")
ax.set_ylim(-1.55, 0.95)
ax.set_title("(b) $\\tau$ by budget $T$; exact two-sided permutation $p$ (120 relabelings)", fontsize=10.5)
ax.legend(fontsize=9, loc="lower right", frameon=True)
ax.text(0.02, 0.97, "smallest attainable two-sided Kendall $p$ with 5 strategies: 0.0167\n"
        "observed $p$ at each bar; descriptive, n=5 seeds (bootstrap CI in (a))",
        transform=ax.transAxes, va="top", fontsize=8.0)
fig.tight_layout()
save(fig, "fig2_kendall_tau")

# ------------------------------------------------------------------ Fig. 3: tau sweep + environment ablations (A4)
SWEEP_TAUS = [1.5, 2, 3, 4, 5]
sweep = {}
for t in SWEEP_TAUS:
    for sd in (0, 1, 2):
        if abs(t - 3.0) < 1e-9:
            d = f"a3_fmnist_deadline_a0.1_s{sd}"
        else:
            d = f"a4_fmnist_sweep_tau{t}_a0.1_s{sd}"
        rows = [r for r in read_history(RES / d / "history.csv") if r["round"] >= 1]
        ep = endpoints(rows)
        ep["rows"] = rows
        ep["mean_rt"] = float(np.mean([r["rt"] for r in rows]))
        sweep.setdefault(t, {})[sd] = ep

ABL = ["bw0", "default", "bw15", "slow20"]
ABL_DIR = {"bw0": "a4_bw0_fmnist_{st}_a0.1_s{sd}", "bw15": "a4_bw15_fmnist_{st}_a0.1_s{sd}",
           "slow20": "a4_slow20_fmnist_{st}_a0.1_s{sd}", "default": "a3_fmnist_{st}_a0.1_s{sd}"}
ABL_LABEL = {"bw0": r"$\sigma_b=0$", "default": r"default ($\sigma_b=0.8$)", "bw15": r"$\sigma_b=1.5$",
             "slow20": r"slow 20\%"}
abl = {}
for setting in ABL:
    for st in ["fedavg", "stc", "poc", "deadline"]:
        for sd in (0, 1, 2):
            d = ABL_DIR[setting].format(st=st, sd=sd)
            rows = [r for r in read_history(RES / d / "history.csv") if r["round"] >= 1]
            rows = [r for r in rows if r["round"] <= 200]
            ep = endpoints(rows)
            ep["rows"] = rows
            abl.setdefault((setting, st), {})[sd] = ep

checks["sweep"] = {str(t): {"wall_R400": ms([sweep[t][sd]["final_wall"] for sd in (0, 1, 2)]),
                            "final_acc": ms([sweep[t][sd]["final_acc"] for sd in (0, 1, 2)]),
                            "acc_T600": ms([sweep[t][sd]["acc_T600"] for sd in (0, 1, 2)]),
                            "acc_T300": ms([sweep[t][sd]["acc_T300"] for sd in (0, 1, 2)]),
                            "mean_rt": ms([sweep[t][sd]["mean_rt"] for sd in (0, 1, 2)])}
                   for t in SWEEP_TAUS}
checks["ablation"] = {f"{s}_{st}": {"wall_R200": ms([abl[(s, st)][sd]["final_wall"] for sd in (0, 1, 2)]),
                                    "acc_T600": ms([abl[(s, st)][sd]["acc_T600"] for sd in (0, 1, 2)]),
                                    "acc_T300": ms([abl[(s, st)][sd]["acc_T300"] for sd in (0, 1, 2)]),
                                    "final_acc": ms([abl[(s, st)][sd]["final_acc"] for sd in (0, 1, 2)])}
                         for s in ABL for st in ["fedavg", "stc", "poc", "deadline"]}

fig = plt.figure(figsize=(12.5, 9.0))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.25)
# (a) acc vs wall for tau sweep
ax = fig.add_subplot(gs[0, 0])
sweep_colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(SWEEP_TAUS)))
for i, t in enumerate(SWEEP_TAUS):
    grid = np.arange(0, 2400 + 1, 5.0)
    mats = []
    for sd in (0, 1, 2):
        rws = sweep[t][sd]["rows"]
        w = np.array([0.0] + [r["wall"] for r in rws])
        a = np.array([rws[0]["acc"]] + [r["acc"] for r in rws])
        idx = np.searchsorted(w, grid, side="right") - 1
        mats.append(a[idx])
    mats = np.array(mats)
    ax.plot(grid, mats.mean(axis=0), color=sweep_colors[i], lw=1.8, label=fr"$\tau={t}$ s")
    ax.fill_between(grid, mats.mean(axis=0) - mats.std(axis=0, ddof=1), mats.mean(axis=0) + mats.std(axis=0, ddof=1),
                    color=sweep_colors[i], alpha=0.12, lw=0)
ax.set_xlim(0, 2400)
ax.set_ylim(0.5, 0.88)
ax.set_xlabel("Simulated wall-clock time $T$ (s)")
ax.set_ylabel("Test accuracy (acc@$T$, step)")
ax.set_title(r"(a) $\tau$-budget sweep: acc@$T$, FMNIST $\alpha=0.1$ (n=3)", fontsize=11)
ax.legend(fontsize=8.5, ncol=2, loc="lower right", frameon=True, title="per-round budget")
# (b) wall@R400 vs tau
ax = fig.add_subplot(gs[0, 1])
walls = [ms([sweep[t][sd]["final_wall"] for sd in (0, 1, 2)]) for t in SWEEP_TAUS]
ax.errorbar(SWEEP_TAUS, [w[0] for w in walls], yerr=[w[1] for w in walls], marker="o", capsize=3, color="#1f77b4", lw=1.8)
for t, (m, s) in zip(SWEEP_TAUS, walls):
    ax.annotate(f"{m:.0f} s", (t, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
ax.set_xlabel(r"Per-round budget $\tau$ (s)")
ax.set_ylabel("Simulated wall-clock for 400 rounds (s)")
ax.set_title(r"(b) Wall-clock to complete $R=400$ vs $\tau$", fontsize=11)
ax.set_xticks(SWEEP_TAUS)
ax.set_ylim(0, 2100)
# (c) bandwidth ablation wall@R200
ax = fig.add_subplot(gs[1, 0])
xs = np.arange(3)
settings3 = ["bw0", "default", "bw15"]
for st, col, mk in [("fedavg", "#1f77b4", "o"), ("stc", "#2ca02c", "s"), ("poc", "#d62728", "^"),
                    ("deadline", "#9467bd", "D")]:
    ys = [ms([abl[(s, st)][sd]["final_wall"] for sd in (0, 1, 2)])[0] for s in settings3]
    ers = [ms([abl[(s, st)][sd]["final_wall"] for sd in (0, 1, 2)])[1] for s in settings3]
    ax.errorbar(xs, ys, yerr=ers, marker=mk, capsize=3, lw=1.8, color=col, label=PRETTY_MD[st])
ax.set_yscale("log")
ax.set_xticks(xs)
ax.set_xticklabels([ABL_LABEL[s].replace("$\\sigma_b", r"$\sigma_b") for s in settings3], fontsize=8.5)
ax.set_ylabel("Simulated wall-clock for 200 rounds (s, log)")
ax.set_title(r"(c) Bandwidth ablation: wall@$R{=}200$", fontsize=11)
ax.text(0.02, 0.04, "FMNIST, $\\alpha=0.1$, $\\tau=3$ s, mean $\\pm$ 1 s.d., log scale", transform=ax.transAxes, fontsize=8.5)
ax.legend(fontsize=8, loc="upper left", frameon=True)
# (d) bandwidth ablation acc@600
ax = fig.add_subplot(gs[1, 1])
w = 0.2
for i, st in enumerate(["fedavg", "stc", "poc", "deadline"]):
    col = {"fedavg": "#1f77b4", "stc": "#2ca02c", "poc": "#d62728", "deadline": "#9467bd"}[st]
    ys = [ms([abl[(s, st)][sd]["acc_T600"] for sd in (0, 1, 2)])[0] for s in settings3]
    ax.bar(xs + (i - 1.5) * w, ys, width=w, color=col, label=PRETTY_MD[st])
ax.set_xticks(xs)
ax.set_xticklabels([ABL_LABEL[s].replace("$\\sigma_b", r"$\sigma_b") for s in settings3], fontsize=8.5)
ax.set_ylim(0.5, 0.95)
ax.set_ylabel("Test accuracy at $T=600$ s")
ax.set_title(r"(d) Bandwidth ablation: acc@600 s", fontsize=11)
ax.text(0.02, 0.04, "FMNIST, $\\alpha=0.1$, $\\tau=3$ s, mean of 3 seeds", transform=ax.transAxes, fontsize=8.5)
ax.legend(fontsize=7.5, loc="upper right", frameon=True, ncol=2)
fig.suptitle("DeadlineFed budget sweep and environment ablations (A4, corrected protocol)", fontsize=12.5, y=0.985)
save(fig, "fig3_sweep_and_ablation")

# ------------------------------------------------------------------ LaTeX / Markdown tables
L = []
L.append(r"\documentclass[10pt]{article}")
L.append(r"\usepackage[margin=1.6cm,landscape]{geometry}")
L.append(r"\usepackage{booktabs,amsmath,amssymb,graphicx}")
L.append(r"\usepackage[font=small]{caption}")
L.append(r"\begin{document}")
MD = []
MD.append("# Manuscript Tables 1–4 (generated from `fl-wallclock\\results\\*\\history.csv`)")
MD.append("")
MD.append("Generated by `tools\\make_manuscript_assets_v03b.py` (v0.3b, 2026-12-28: Kendall p by 120 label permutations, "
          "exact paired-seed bootstrap CI, sign test with ties dropped first). Conventions: acc@R = max test accuracy within first R rounds; "
          "acc@T = test accuracy of last logged round with wall ≤ T (step, no interpolation); † = at least one seed censored at T "
          "(final wall-clock < T). mean ± sample s.d. over seeds 0–4.")
MD.append("")

# ---------- Table 1
cap1 = ("FashionMNIST under the round budget: best test accuracy within the first $R$ rounds (acc@$R$), "
        "mean $\\pm$ s.d. over five paired seeds. The pre-registered ordering is at $R=100$.")
MD_rows1 = []
for a in (0.1, 0.5):
    for st in STRATS5:
        row = [str(a), PRETTY_MD[st]] + [cell(*t1[(a, st)][R]) for R in RS]
        MD_rows1.append(row)
MD.append("**Table 1.** " + cap1); MD.append("")
MD.append("| α | Strategy | acc@R50 | acc@R100 | acc@R200 | acc@R400 |"); MD.append("|---|---|---|---|---|---|")
for r in MD_rows1:
    MD.append("| " + " | ".join(r) + " |")
MD.append("")
L.append(r"\begin{table}[htbp]\centering\small")
L.append(r"\caption{" + cap1 + r"}")
L.append(r"\label{tab:roundbudget}")
L.append(r"\begin{tabular}{lcccccc}")
L.append(r"\toprule")
L.append(r" & & \multicolumn{4}{c}{acc@$R$} \\")
L.append(r"\cmidrule(lr){3-6}")
L.append(r"$\alpha$ & Strategy & $R=50$ & $R=100$ & $R=200$ & $R=400$ \\")
L.append(r"\midrule")
for a in (0.1, 0.5):
    if a == 0.5:
        L.append(r"\midrule")
    for st in STRATS5:
        cells = [f"${t1[(a, st)][R][0]:.4f} \\pm {t1[(a, st)][R][1]:.4f}$" for R in RS]
        L.append(f"{a} & {PRETTY[st]} & " + " & ".join(cells) + r" \\")
L.append(r"\bottomrule\end{tabular}\end{table}")
L.append("")

# ---------- Table 2
cap2 = ("Wall-clock budget: test accuracy of the last logged round with simulated wall-clock $\\le T$ (acc@$T$, step convention; "
        "no interpolation), mean $\\pm$ s.d. over five paired seeds. $^\\dagger$ marks cells where at least one seed "
        "was censored at $T$ (its run ended before $T$; its final accuracy is carried forward). $R_{\\mathrm{cap}}$ is the "
        "round cap of each strategy and is not a comparison criterion.")
MD.append("**Table 2.** " + cap2); MD.append("")
L.append(r"\begin{table}[htbp]\centering\small")
L.append(r"\caption{" + cap2 + r"}")
L.append(r"\label{tab:wallclock}")
L.append(r"\begin{tabular}{lccccc}")
L.append(r"\toprule")
L.append(r"Dataset & $\alpha$ & Strategy & acc@300 s & acc@600 s & acc@1200 s & acc@2400 s \\")
for ds in ("FMNIST", "CIFAR"):
    ds_lab = "FashionMNIST" if ds == "FMNIST" else "CIFAR-10 (P1)"
    MD.append(f"**{ds_lab}**"); MD.append("")
    MD.append("| α | Strategy | acc@300 s | acc@600 s | acc@1200 s | acc@2400 s |"); MD.append("|---|---|---|---|---|---|")
    L.append(r"\midrule")
    for a in (0.1, 0.5):
        for st in STRATS6:
            md_cells, tex_cells = [], []
            for T in TS:
                m, s, cens = t2[(ds, a, st)][T]
                dag = "†" if cens else ""
                md_cells.append(f"{m:.4f}±{s:.4f}{dag}")
                tex_cells.append(f"${m:.4f} \\pm {s:.4f}$" + (r"$^\dagger$" if cens else ""))
            MD.append(f"| {a} | {PRETTY_MD[st]} | " + " | ".join(md_cells) + " |")
            L.append(f"{ds_lab.split(' ')[0]} & {a} & {PRETTY[st]} & " + " & ".join(tex_cells) + r" \\")
        if a == 0.1:
            L.append(r"\cmidrule(lr){2-7}")
    MD.append("")
L.append(r"\bottomrule\end{tabular}\end{table}")
cens_txt = "; ".join(f"{ds} α={a} {PRETTY_MD[st]} T={T}: {c}/5" for ds, a, st, T, c in cens_notes)
if not cens_txt:
    cens_txt = "none"
MD.append(f"Censored cells (†): {cens_txt}."); MD.append("")
L.append(r"\noindent\footnotesize Censored cells: " + cens_txt.replace("α", r"$\alpha$") + ".")
L.append("")

# ---------- Table 3
cap3 = ("Paired differences (baseline $-$ DeadlineFed) at the common wall-clock budgets, mean $\\pm$ s.d. over five paired seeds, "
        "with $k/5$ = number of seeds with a positive difference. The main comparison is the common-coverage $T=2400$~s column; "
        "the final-round difference ($\\Delta_{\\mathrm{final}}$) is shown for reference only (round caps differ) and is not used "
        "in the main comparison. Exact two-sided sign-test $p$ after dropping ties ($n$ = wins + losses): with no ties, $k=5$ or "
        "$0$ gives $p=0.0625$, $k=4$ or $1$ gives $p=0.375$, $k=3$ or $2$ gives $p=1$; with one tie ($n=4$) three wins and one loss "
        "give $p=0.625$ (FashionMNIST $\\alpha=0.5$, STC at $T=2400$~s: 3 wins, 1 tie, 1 loss).")
MD.append("**Table 3.** " + cap3); MD.append("")
L.append(r"\begin{table}[htbp]\centering\footnotesize")
L.append(r"\caption{" + cap3 + r"}")
L.append(r"\label{tab:paired}")
L.append(r"\begin{tabular}{llcccccc}")
L.append(r"\toprule")
L.append(r"Dataset & $\alpha$ & Baseline & $\\Delta$@300 s & $\\Delta$@600 s & $\\Delta$@1200 s & $\\Delta$@2400 s & $\\Delta_{\\mathrm{final}}$ \\")
for ds in ("FMNIST", "CIFAR"):
    ds_lab = "FashionMNIST" if ds == "FMNIST" else "CIFAR-10 (P1)"
    MD.append(f"**{ds_lab}**"); MD.append("")
    MD.append("| α | Baseline | Δ@300 s | Δ@600 s | Δ@1200 s | Δ@2400 s | Δ_final |"); MD.append("|---|---|---|---|---|---|---|")
    L.append(r"\midrule")
    for a in (0.1, 0.5):
        for b in ["fedavg", "fedprox", "stc", "poc", "oort"]:
            row = t3[(ds, a, b)]
            md_cells, tex_cells = [], []
            for T in [300, 600, 1200, 2400]:
                m, s, k = row[T]
                md_cells.append(f"{m:+.4f}±{s:.4f} ({k}/5)")
                tex_cells.append(f"${m:+.4f} \\pm {s:.4f}$ ({k}/5)")
            m, s, k = row["final"]
            md_cells.append(f"{m:+.4f}±{s:.4f} ({k}/5)")
            tex_cells.append(f"${m:+.4f} \\pm {s:.4f}$ ({k}/5)")
            MD.append(f"| {a} | {PRETTY_MD[b]} | " + " | ".join(md_cells) + " |")
            L.append(f"{ds_lab.split(' ')[0]} & {a} & {PRETTY[b]} & " + " & ".join(tex_cells) + r" \\")
        if a == 0.1:
            L.append(r"\cmidrule(lr){2-8}")
    MD.append("")
L.append(r"\bottomrule\end{tabular}\end{table}")
MD.append(""); MD.append("")

# ---------- Table 4
cap4 = ("Time-to-target TTT($x$) in simulated wall-clock seconds: the simulated time of the first round whose test accuracy is "
        "at least $x$ (step evaluation), mean $\\pm$ s.d. over five seeds. All seeds reach every target. Thresholds: "
        "FashionMNIST 0.80 (pre-registered) and 0.85 (supplementary); CIFAR-10 0.25 and 0.30.")
MD.append("**Table 4.** " + cap4); MD.append("")
L.append(r"\begin{table}[htbp]\centering\small")
L.append(r"\caption{" + cap4 + r"}")
L.append(r"\label{tab:ttt}")
L.append(r"\begin{tabular}{llcccc}")
L.append(r"\toprule")
L.append(r" & & \multicolumn{2}{c}{FashionMNIST} & \multicolumn{2}{c}{CIFAR-10 (P1)} \\")
L.append(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}")
L.append(r"$\alpha$ & Strategy & TTT(0.80) & TTT(0.85) & TTT(0.25) & TTT(0.30) \\")
MD.append("| α | Strategy | FMNIST TTT(0.80) | FMNIST TTT(0.85) | CIFAR-10 TTT(0.25) | CIFAR-10 TTT(0.30) |")
MD.append("|---|---|---|---|---|---|")
for a in (0.1, 0.5):
    if a == 0.5:
        L.append(r"\midrule")
    for st in STRATS6:
        md_cells, tex_cells = [], []
        for ds, x in [("FMNIST", 0.80), ("FMNIST", 0.85), ("CIFAR", 0.25), ("CIFAR", 0.30)]:
            (m, s), reach = t4[(ds, a, st)][x]
            md_cells.append(f"{m:.1f}±{s:.1f}")
            tex_cells.append(f"${m:.1f} \\pm {s:.1f}$")
        MD.append(f"| {a} | {PRETTY_MD[st]} | " + " | ".join(md_cells) + " |")
        L.append(f"{a} & {PRETTY[st]} & " + " & ".join(tex_cells) + r" \\")
MD.append("")
L.append(r"\bottomrule\end{tabular}\end{table}")
L.append(r"\end{document}")

(OUT / "Manuscript_tables_v0.3_2026-12-28.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
(OUT / "Manuscript_tables_v0.3_2026-12-28.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
(OUT / "recomputed_checks_v0.3.json").write_text(json.dumps(checks, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

# ---------- Table S1 (best@T) markdown, same format as the 2026-12-27 file
S1 = []
S1.append("# Table S1 — best@$T$ (robustness check)")
S1.append("")
S1.append("Generated by direct recomputation from `fl-wallclock\\results\\*\\history.csv` and `results_v03\\v03_*` "
          "(v0.3 after B1: FMNIST DeadlineFed 900 rounds; FMNIST Oort-style $\\alpha=0.1$ seed 1 480 rounds; same runs as Tables 1–4). "
          "best@T = the maximum test accuracy among logged evaluation rounds with wall-clock $\\le T$ (step convention). "
          "mean ± sample s.d. over five paired seeds 0–4. No cell is censored at any budget (every run ends after $T=2400$ s).")
S1.append("")
S1.append("**Table S1.** Best test accuracy attained at any logged round with simulated wall-clock $\le T$ (best@$T$), mean $\pm$ s.d. over five paired seeds; robustness companion to Table 2 (step convention).")
S1.append("")
for ds, lab in (("FMNIST", "FashionMNIST"), ("CIFAR", "CIFAR-10 (P1)")):
    S1.append("**%s**" % lab); S1.append("")
    S1.append("| α | Strategy | best@300 s | best@600 s | best@1200 s | best@2400 s |"); S1.append("|---|---|---|---|---|---|")
    for a in (0.1, 0.5):
        for st in STRATS6:
            cells = [cell(*ms([main[(ds, a, st)][sd][f"best_T{T}"] for sd in SEEDS])) for T in TS]
            S1.append("| %s | %s | %s |" % (a, PRETTY_MD[st], " | ".join(cells)))
    S1.append("")
(OUT / "Table_S1_best_at_T_v0.3.md").write_text("\n".join(S1) + "\n", encoding="utf-8")

# print compact summary
print("== checks ==")
print(json.dumps({k: checks[k] for k in ("table1_accR100", "table2_spot", "table3_spot", "table4_spot")}, indent=1, ensure_ascii=False))
print("== fig2 tau (best@R100 vs step acc@T) ==")
print(json.dumps(checks["fig2_tau_bestR100_vs_stepT"], indent=0, ensure_ascii=False))
print("b1 recompute cross-check:", checks["fig2_tau_matches_b1_recompute"])
print("== censored =="); print(cens_txt)
print("== sweep ==")
for t in SWEEP_TAUS:
    c = checks["sweep"][str(t)]
    print(t, "wall", tuple(round(x, 1) for x in c["wall_R400"]), "final", tuple(round(x, 4) for x in c["final_acc"]),
          "a300", tuple(round(x, 4) for x in c["acc_T300"]), "a600", tuple(round(x, 4) for x in c["acc_T600"]),
          "rt", tuple(round(x, 3) for x in c["mean_rt"]))
print("== ablation ==")
for s in ABL:
    for st in ["fedavg", "stc", "poc", "deadline"]:
        c = checks["ablation"][f"{s}_{st}"]
        print(s, st, "wall", tuple(round(x, 1) for x in c["wall_R200"]), "a300", tuple(round(x, 4) for x in c["acc_T300"]),
              "a600", tuple(round(x, 4) for x in c["acc_T600"]), "final", tuple(round(x, 4) for x in c["final_acc"]))
print("wrote", OUT)
