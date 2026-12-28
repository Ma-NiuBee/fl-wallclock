# -*- coding: utf-8 -*-
"""A3 analysis: rounds-vs-wall-clock ranking reversal (pre-registered in
outputs\\A3_实验协议.md).

Reads results/a3_fmnist_<strategy>_a<alpha>_s<seed>/history.csv and writes:
  - D3.1_排名反转汇总表.csv / .md   (per-run endpoints + per-cell mean/std)
  - D3.2_tau表.csv / .md            (Kendall tau for (R=100 rounds, T) pairs)
  - D3.2_time_to_target表.csv / .md
  - D3.2_acc_vs_rounds_a{alpha}.png, D3.2_acc_vs_wallclock_a{alpha}.png
  - D3.2_tau_vs_T.png
All numbers come from history.csv; bootstrap CIs resample seeds with pairing.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

STRATEGIES = ["fedavg", "fedprox", "stc", "poc", "deadline"]
SEEDS = [0, 1, 2, 3, 4]
ALPHAS = [0.1, 0.5]
ROUND_BUDGETS = [50, 100, 200, 400]
TIME_BUDGETS = [100, 200, 300, 600, 1200, 1800, 2400, 3600]
TARGETS = [0.75, 0.78, 0.80]
DEADLINE_TAU = 3.0


def read_history(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc", "") == "":
                continue
            rows.append({
                "round": int(r["round"]),
                "wall": float(r["wall_time_s"]),
                "rt": float(r["round_time_s"]),
                "acc": float(r["test_acc"]),
                "keep": float(r["avg_keep"]) if r.get("avg_keep", "") != "" else None,
                "fallback": r.get("fallback", ""),
                "over": r.get("over_budget_s", ""),
            })
    return rows


def endpoints(rows):
    ep = {}
    for R in ROUND_BUDGETS:
        vals = [r["acc"] for r in rows if r["round"] <= R]
        ep[f"acc_R{R}"] = max(vals) if vals else float("nan")
    final_wall = rows[-1]["wall"]
    final_acc = rows[-1]["acc"]
    for T in TIME_BUDGETS:
        # v0.3 fix (2026-12-27): step convention as declared in the manuscript -
        # test_acc of the LAST logged round with wall <= T (no interpolation).
        # The earlier max(vals) (best@T) was the wrong convention and made
# older v0.2 tables omitted from the public repository
        sub = [r["acc"] for r in rows if r["wall"] <= T]
        ep[f"acc_T{T}"] = sub[-1] if sub else float("nan")
        ep[f"censored_T{T}"] = int(final_wall < T)
    for d in TARGETS:
        hit = next((r for r in rows if r["acc"] >= d), None)
        tag = f"{int(round(d * 100)):03d}"
        ep[f"reached_{tag}"] = int(hit is not None)
        ep[f"ttt_s_{tag}"] = hit["wall"] if hit else float("nan")
        ep[f"ttt_round_{tag}"] = hit["round"] if hit else float("nan")
        ep[f"ttt_censored_s_{tag}"] = final_wall if hit is None else float("nan")
    ep["final_acc"] = final_acc
    ep["final_wall"] = final_wall
    # deadline diagnostics
    fb = [r["fallback"] for r in rows if r["fallback"] not in ("", None)]
    ov = [float(r["over"]) for r in rows if r["over"] not in ("", None)]
    rts = [r["rt"] for r in rows[1:]]
    ep["deadline_rows"] = len(fb)
    ep["fallback_rows"] = sum(1 for x in fb if str(x) not in ("0", "0.0"))
    ep["over_rows"] = sum(1 for x in ov if x > 1e-9)
    ep["over_max"] = max(ov) if ov else float("nan")
    ep["rt_max"] = max(rts) if rts else float("nan")
    ep["rt_mean"] = float(np.mean(rts)) if rts else float("nan")
    ep["rt_over_tau"] = sum(1 for x in rts if x > DEADLINE_TAU + 1e-6)
    ep["keep_mean"] = float(np.mean([r["keep"] for r in rows[1:] if r["keep"] is not None])) if rows[1:] else float("nan")
    return ep


def load_all(results_root):
    runs = defaultdict(dict)  # (alpha, strategy) -> seed -> (ep, rows)
    for alpha in ALPHAS:
        for s in STRATEGIES:
            for seed in SEEDS:
                name = f"a3_fmnist_{s}_a{alpha}_s{seed}"
                d = os.path.join(results_root, name)
                h = os.path.join(d, "history.csv")
                if not os.path.isfile(h):
                    continue
                rows = read_history(h)
                runs[(alpha, s)][seed] = (endpoints(rows), rows)
    return runs


def paired_bootstrap(arr, n_boot=10000, rng=None):
    """arr: shape (n_seeds, n_strategies). Resample seed indices with pairing.
    Returns mean over seeds and 95% percentile CI of the mean."""
    n = arr.shape[0]
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    return float(np.mean(arr)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def mean_std(vals):
    vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def fmt(m, s):
    if np.isnan(m):
        return "n/a"
    return f"{m:.4f}±{s:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    runs = load_all(args.results_root)
    missing = [(a, s, sd) for a in ALPHAS for s in STRATEGIES for sd in SEEDS
               if sd not in runs.get((a, s), {})]
    print("loaded cells:", sum(len(v) for v in runs.values()), "missing:", len(missing))
    if missing:
        print("WARNING missing runs:", missing[:10])

    # ---------- D3.1 per-run CSV ----------
    ep_keys = sorted(next(iter(next(iter(runs.values())).values()))[0].keys())
    d31 = os.path.join(args.out_dir, "D3.1_排名反转汇总表.csv")
    with open(d31, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "strategy", "seed"] + ep_keys)
        for a in ALPHAS:
            for s in STRATEGIES:
                for sd in SEEDS:
                    if sd not in runs.get((a, s), {}):
                        continue
                    ep = runs[(a, s)][sd][0]
                    w.writerow([a, s, sd] + [ep[k] for k in ep_keys])

    # ---------- summary MD ----------
    md = []
    md.append("# D3.1 排名反转汇总表（A3，5 seeds）\n")
    md.append("- 数据：`results/a3_fmnist_<strategy>_a<alpha>_s<seed>/history.csv`（400 轮，eval_every=1）；"
              "由 `tools/analyze_a3.py` 复算。")
    md.append("- 每格为该策略 5 个配对 seed 的 mean±std（ddof=1）；"
              "`Acc_T` 为墙钟预算下的最大 test_acc（步进约定；若运行在 T 前结束则取末精度并删失，见删失列）；"
              "`τ_max/τ_mean` 为该运行 `round_time_s` 的最大/均值；deadline 行另给 fallback/over-budget 计数。\n")

    for a in ALPHAS:
        md.append(f"## α = {a}\n")
        md.append("### 轮数预算精度 Acc_R（mean±std, n=5）\n")
        md.append("| 策略 | R=50 | R=100 | R=200 | R=400（末） |")
        md.append("|---|---|---|---|---|")
        for s in STRATEGIES:
            cells = []
            for R in ROUND_BUDGETS:
                m, sd_ = mean_std([runs[(a, s)][sd][0][f"acc_R{R}"] for sd in SEEDS if sd in runs.get((a, s), {})])
                cells.append(fmt(m, sd_))
            md.append(f"| {s} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("### 墙钟预算精度 Acc_T（mean±std, n=5；括号内为删失数 k/5）\n")
        md.append("| 策略 | T=300 | T=600 | T=1200 | T=1800 | T=2400 |")
        md.append("|---|---|---|---|---|---|")
        for s in STRATEGIES:
            cells = []
            for T in [300, 600, 1200, 1800, 2400]:
                sub = [sd for sd in SEEDS if sd in runs.get((a, s), {})]
                m, sd_ = mean_std([runs[(a, s)][sd][0][f"acc_T{T}"] for sd in sub])
                cens = sum(runs[(a, s)][sd][0][f"censored_T{T}"] for sd in sub)
                cells.append(f"{fmt(m, sd_)} ({cens}/{len(sub)})")
            md.append(f"| {s} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("### 达到目标精度的墙钟时间 TTT（秒；达到者 mean±std，达到率 k/5）\n")
        md.append("| 策略 | δ=0.75 | δ=0.78 | δ=0.80 |")
        md.append("|---|---|---|---|")
        for s in STRATEGIES:
            cells = []
            for d in TARGETS:
                tag = f"{int(round(d * 100)):03d}"
                sub = [sd for sd in SEEDS if sd in runs.get((a, s), {})]
                hit = [runs[(a, s)][sd][0][f"ttt_s_{tag}"] for sd in sub if runs[(a, s)][sd][0][f"reached_{tag}"]]
                m, sd_ = mean_std(hit)
                cells.append(f"{fmt(m, sd_)} ({len(hit)}/{len(sub)})")
            md.append(f"| {s} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("### deadline 诊断（2 alpha 合并前的行级核对，取 5 seeds 运行内统计）\n")
        md.append("| seed | fallback 行 | over_budget 行 | max over_budget_s | round_time max | round_time mean | 超 τ 行 | 平均 keep |")
        md.append("|---|---|---|---|---|---|---|---|")
        for sd in SEEDS:
            if sd not in runs.get((a, "deadline"), {}):
                continue
            ep = runs[(a, "deadline")][sd][0]
            md.append(f"| {sd} | {ep['fallback_rows']} | {ep['over_rows']} | {ep['over_max']:.4g} | "
                      f"{ep['rt_max']:.4f} | {ep['rt_mean']:.4f} | {ep['rt_over_tau']} | {ep['keep_mean']:.4f} |")
        md.append("")

    # ---------- paired differences + bootstrap CI ----------
    md.append("## 配对差与 bootstrap 95% CI（Acc_R100 / Acc_T600 / Acc_T1200）\n")
    md.append("按 seed 配对重采样（10,000 次）；每格为“该策略均值 [CI]”与相对 fedavg 的配对差 mean±std。\n")
    for a in ALPHAS:
        md.append(f"### α = {a}\n")
        md.append("| 策略 | Acc_R100 mean [95%CI] | 配对差 vs fedavg | Acc_T600 mean [95%CI] | 配对差 vs fedavg | Acc_T1200 mean [95%CI] | 配对差 vs fedavg |")
        md.append("|---|---|---|---|---|---|---|")
        for s in STRATEGIES:
            sub = [sd for sd in SEEDS if sd in runs.get((a, s), {}) and sd in runs.get((a, "fedavg"), {})]
            cells = []
            for key in ["acc_R100", "acc_T600", "acc_T1200"]:
                arr_s = np.array([runs[(a, s)][sd][0][key] for sd in sub])
                arr_f = np.array([runs[(a, "fedavg")][sd][0][key] for sd in sub])
                m, lo, hi = paired_bootstrap(arr_s[:, None], args.n_boot, rng)
                diff = arr_s - arr_f
                cells.append(f"{m:.4f} [{lo:.4f}, {hi:.4f}]")
                cells.append(f"{np.mean(diff):+.4f}±{np.std(diff, ddof=1):.4f}")
            md.append(f"| {s} | " + " | ".join(cells) + " |")
        md.append("")

    with open(os.path.join(args.out_dir, "D3.1_排名反转汇总表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # ---------- tau table ----------
    tau_rows = []
    tau_md = ["# D3.2 轮数口径 vs 墙钟口径的 Kendall τ 表\n",
              "轮数口径固定 R=100（Acc_R100 的 5-seed 均值）；墙钟口径为各 T 下 Acc_T 的 5-seed 均值。",
              "τ 用 scipy.stats.kendalltau（average 秩）；CI 为按 seed 配对 bootstrap 10,000 次的 2.5%/97.5% 分位。",
              "翻转序对 = 在两种排序中相对次序相反的策略对。\n"]
    for a in ALPHAS:
        tau_md.append(f"## α = {a}\n")
        tau_md.append("| T (s) | Kendall τ [95%CI] | p | 排序（轮数 R=100） | 排序（墙钟 T） | 翻转序对 |")
        tau_md.append("|---|---|---|---|---|---|")
        for T in [300, 600, 1200, 1800, 2400]:
            sub = [sd for sd in SEEDS if all(sd in runs.get((a, s), {}) for s in STRATEGIES)]
            if len(sub) < 2:
                continue
            ar = np.array([[runs[(a, s)][sd][0]["acc_R100"] for s in STRATEGIES] for sd in sub])
            at = np.array([[runs[(a, s)][sd][0][f"acc_T{T}"] for s in STRATEGIES] for sd in sub])
            mr, mt = ar.mean(0), at.mean(0)
            tau, pval = kendalltau(mr, mt)
            boot_tau = []
            for _ in range(2000):
                idx = rng.integers(0, len(sub), size=len(sub))
                tb, _ = kendalltau(ar[idx].mean(0), at[idx].mean(0))
                if not np.isnan(tb):
                    boot_tau.append(tb)
            lo, hi = (np.percentile(boot_tau, 2.5), np.percentile(boot_tau, 97.5)) if boot_tau else (np.nan, np.nan)
            order_r = [STRATEGIES[i] for i in np.argsort(-mr)]
            order_t = [STRATEGIES[i] for i in np.argsort(-mt)]
            flips = []
            for i in range(len(STRATEGIES)):
                for j in range(i + 1, len(STRATEGIES)):
                    a1, b1 = STRATEGIES[i], STRATEGIES[j]
                    if (mr[i] - mr[j]) * (mt[i] - mt[j]) < 0:
                        flips.append(f"{a1}/{b1}")
            tau_rows.append([a, T, tau, lo, hi, pval, ">".join(order_r), ">".join(order_t), ";".join(flips)])
            tau_md.append(f"| {T} | {tau:.3f} [{lo:.3f}, {hi:.3f}] | {pval:.3f} | {' > '.join(order_r)} | {' > '.join(order_t)} | {', '.join(flips) if flips else '—'} |")
        tau_md.append("")
    with open(os.path.join(args.out_dir, "D3.2_tau表.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "T_s", "kendall_tau", "ci_lo", "ci_hi", "p_value", "order_rounds_R100", "order_wallclock_T", "flipped_pairs"])
        w.writerows(tau_rows)
    with open(os.path.join(args.out_dir, "D3.2_tau表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(tau_md) + "\n")

    # ---------- time-to-target table ----------
    ttt_md = ["# D3.2 Time-to-target 表（达到率与达到者墙钟；删除线=删失规则见协议 §5）\n",
              "每格：达到率 k/5；达到者 TTT 墙钟(s) mean±std；达到者轮数 mean±std。未达到=删失，不插值。\n"]
    for a in ALPHAS:
        ttt_md.append(f"## α = {a}\n")
        ttt_md.append("| 策略 | δ | 达到率 | TTT_s (mean±std) | TTT_round (mean±std) | 删失者末墙钟 (mean) |")
        ttt_md.append("|---|---|---|---|---|---|")
        for s in STRATEGIES:
            for d in TARGETS:
                tag = f"{int(round(d * 100)):03d}"
                sub = [sd for sd in SEEDS if sd in runs.get((a, s), {})]
                hit = [runs[(a, s)][sd][0] for sd in sub if runs[(a, s)][sd][0][f"reached_{tag}"]]
                ms, ss = mean_std([e[f"ttt_s_{tag}"] for e in hit])
                mr_, sr = mean_std([e[f"ttt_round_{tag}"] for e in hit])
                cens = [e[f"ttt_censored_s_{tag}"] for sd in sub for e in [runs[(a, s)][sd][0]] if not e[f"reached_{tag}"]]
                ttt_md.append(f"| {s} | {d:.2f} | {len(hit)}/{len(sub)} | {fmt(ms, ss)} | {fmt(mr_, sr)} | "
                              f"{(np.mean(cens) if cens else float('nan')):.1f} |")
        ttt_md.append("")
    with open(os.path.join(args.out_dir, "D3.2_time_to_target表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ttt_md) + "\n")

    # ---------- plots ----------
    colors = {"fedavg": "#1f77b4", "fedprox": "#ff7f0e", "stc": "#2ca02c", "poc": "#d62728", "deadline": "#9467bd"}
    for a in ALPHAS:
        # acc vs rounds
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for s in STRATEGIES:
            sub = [sd for sd in SEEDS if sd in runs.get((a, s), {})]
            if not sub:
                continue
            arr = np.array([[r["acc"] for r in runs[(a, s)][sd][1]] for sd in sub])
            rs = np.array([r["round"] for r in runs[(a, s)][sub[0]][1]])
            m = arr.mean(0); sd_ = arr.std(0, ddof=1)
            ax.plot(rs, m, label=s, color=colors[s], lw=1.8)
            ax.fill_between(rs, m - sd_, m + sd_, alpha=0.15, color=colors[s])
        ax.axvline(100, ls="--", color="gray", lw=1)
        ax.set_xlabel("Communication rounds")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"FashionMNIST α={a}: accuracy vs rounds (mean±1std, 5 seeds)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"D3.2_acc_vs_rounds_a{a}.png"), dpi=160)
        plt.close(fig)

        # acc vs wall-clock (step convention, mean ± 1 std on a time grid; each strategy drawn
        # up to the minimum end time among its seeds)
        grid = np.arange(0, 2400 + 1, 10.0)
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for s in STRATEGIES:
            sub = [sd for sd in SEEDS if sd in runs.get((a, s), {})]
            if not sub:
                continue
            curves = []
            end_min = min(runs[(a, s)][sd][1][-1]["wall"] for sd in sub)
            for sd in sub:
                rows = runs[(a, s)][sd][1]
                w = np.array([r["wall"] for r in rows]); ac = np.array([r["acc"] for r in rows])
                idx = np.searchsorted(w, grid, side="right") - 1
                idx = np.clip(idx, 0, len(ac) - 1)
                curves.append(ac[idx])
            curves = np.array(curves)
            m = curves.mean(0); sd_ = curves.std(0, ddof=1)
            mask = grid <= end_min
            ax.plot(grid[mask], m[mask], label=s, color=colors[s], lw=1.8)
            ax.fill_between(grid[mask], (m - sd_)[mask], (m + sd_)[mask], alpha=0.15, color=colors[s])
        for T in [300, 600, 1200, 1800, 2400]:
            ax.axvline(T, ls="--", color="gray", lw=0.9)
        ax.set_xlim(0, 2400)
        ax.set_xlabel("Simulated wall-clock time (s)")
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"FashionMNIST α={a}: accuracy vs wall-clock (mean±1std, 5 seeds)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"D3.2_acc_vs_wallclock_a{a}.png"), dpi=160)
        plt.close(fig)

    # tau(T) curve
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    gridT = [100, 150, 200, 300, 450, 600, 900, 1200, 1500, 1800, 2100, 2400, 3000, 3600]
    for a, mk in zip(ALPHAS, ["o-", "s--"]):
        taus, Ts = [], []
        for T in gridT:
            sub = [sd for sd in SEEDS if all(sd in runs.get((a, s), {}) for s in STRATEGIES)]
            if len(sub) < 2:
                continue
            ar = np.array([[runs[(a, s)][sd][0]["acc_R100"] for s in STRATEGIES] for sd in sub])
            # v0.3 fix: step convention (last row with wall <= T), not max over wall <= T
            at = np.array([[next((r["acc"] for r in reversed(runs[(a, s)][sd][1]) if r["wall"] <= T), float("nan"))
                            for s in STRATEGIES] for sd in sub])
            if np.any(np.isnan(at)):
                continue
            tau, _ = kendalltau(ar.mean(0), at.mean(0))
            Ts.append(T); taus.append(tau)
        ax.plot(Ts, taus, mk, label=f"α={a}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Wall-clock budget T (s)   [round budget fixed R=100]")
    ax.set_ylabel("Kendall τ (rounds ranking vs wall-clock ranking)")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "D3.2_tau_vs_T.png"), dpi=160)
    plt.close(fig)

    print("wrote outputs to", args.out_dir)


if __name__ == "__main__":
    main()
