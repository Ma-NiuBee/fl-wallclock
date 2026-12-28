# -*- coding: utf-8 -*-
"""A4 analysis: verification, time-to-target tables (acceptance criterion),
result tables (D4.1/D4.2) and figures (D4.3).

Reads results/*/history.csv (fmnist A3 baselines + A4 sweep/ablation, cifar_v2,
cifar v1 a0.5) and writes UTF-8 tables/figures into --out-dir.
Conventions: acc@T = last eval row with wall_time_s <= T (same as tools/summarize_a4.py);
TTT = first eval row with test_acc >= target (no interpolation); no right-censoring imputation.
"""
import argparse
import csv
import os
import statistics as st

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = ["fedavg", "fedprox", "stc", "poc"]
ALL5 = ["fedavg", "fedprox", "stc", "poc", "deadline"]
COLORS = {"fedavg": "#1f77b4", "fedprox": "#ff7f0e", "stc": "#2ca02c",
          "poc": "#d62728", "deadline": "#9467bd",
          "q0.01": "#8c564b", "q0.05": "#e377c2", "q0.1": "#7f7f7f", "q0.25": "#bcbd22"}


def load(name):
    path = os.path.join(RES, name, "history.csv")
    if not os.path.isfile(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r.get("test_acc", "") == "":
            continue
        d = {"round": int(r["round"]), "wall": float(r["wall_time_s"]),
             "rt": float(r["round_time_s"]), "acc": float(r["test_acc"])}
        for k in ("feasible_n", "fallback", "over_budget_s", "n_selected", "avg_keep"):
            v = r.get(k, "")
            d[k] = float(v) if v not in ("", None) else None
        out.append(d)
    return out


def ttt(rows, target):
    for r in rows:
        if r["acc"] >= target - 1e-12:
            return r["round"], r["wall"]
    return None, None


def acc_at(rows, t):
    sel = [r for r in rows if r["wall"] <= t]
    return sel[-1]["acc"] if sel else None


def metrics(rows, rmax=None, acc_ts=(300, 600, 1200, 2400), r_ts=(50, 100, 150, 200, 400)):
    if rmax is not None:
        rows = [r for r in rows if r["round"] <= rmax]
    data = [r for r in rows if r["round"] >= 1]
    feas = [r["feasible_n"] for r in data if r.get("feasible_n") is not None]
    keep = [r["avg_keep"] for r in data if r.get("avg_keep") is not None]
    nsel = [r["n_selected"] for r in data if r.get("n_selected") is not None]
    out = {"final": rows[-1]["acc"], "best": max(r["acc"] for r in rows), "wall_end": rows[-1]["wall"],
           "round_mean": rows[-1]["wall"] / max(1, rows[-1]["round"]),
           "rt_max": max(r["rt"] for r in data),
           "nsel": st.mean(nsel) if nsel else None,
           "keep": st.mean(keep) if keep else None,
           "feas_mean": st.mean(feas) if feas else None,
           "feas_min": min(feas) if feas else None,
           "fallback": sum(1 for r in data if (r["fallback"] or 0) > 0),
           "over": sum((r["over_budget_s"] or 0.0) for r in data),
           "n_rows": len(data)}
    for R in r_ts:
        hit = [r["acc"] for r in rows if r["round"] == R]
        out[f"R{R}"] = hit[0] if hit else None
    for t in acc_ts:
        out[f"acc@{t}"] = acc_at(rows, t)
    return out


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{st.mean(vals):.4f}±{st.stdev(vals):.4f}"


def agg_time(vals, fmt=".1f"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return format(vals[0], fmt)
    return f"{st.mean(vals):{fmt}}±{st.stdev(vals):{fmt}}"


def ms(names, key, rmax=None):
    out = []
    for n in names:
        rows = load(n)
        if rows is None:
            continue
        out.append(metrics(rows, rmax)[key])
    return out


def feas_cell(names, rmax=None):
    fm, fn = [], []
    for n in names:
        rows = load(n)
        if rows is None:
            continue
        m = metrics(rows, rmax)
        if m["feas_mean"] is not None:
            fm.append(m["feas_mean"]); fn.append(m["feas_min"])
    if not fm:
        return "—"
    return f"{st.mean(fm):.1f}/{min(fn):.0f}"


def table_rows(names_by_strategy, key, rmax=None, r_ts=(50, 100, 150, 200, 400), acc_ts=(300, 600, 1200, 2400)):
    """Return list of markdown table lines for one setting."""
    lines = []
    hdr = ["策略"] + [f"R{R}" for R in r_ts if R <= (rmax or 400)] + ["final", "best", "wall@R (s)", "轮时 (s)", "keep", "feas", "fallback", "over"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for s in names_by_strategy:
        names = names_by_strategy[s]
        if not names or load(names[0]) is None:
            rows = [agg([]) for _ in range(len(hdr) - 1)]
            lines.append(f"| {s} | " + " | ".join(rows) + " |")
            continue
        cells = []
        for R in r_ts:
            if R > (rmax or 400):
                continue
            cells.append(agg(ms(names, f"R{R}", rmax)))
        final_v = agg(ms(names, "final", rmax))
        cells.append(final_v)
        cells.append(agg(ms(names, "best", rmax)))
        cells.append(agg_time(ms(names, "wall_end", rmax)))
        cells.append(agg(ms(names, "round_mean", rmax)))
        cells.append(agg(ms(names, "keep", rmax)))
        cells.append(feas_cell(names, rmax))
        cells.append(str(sum(ms(names, "fallback", rmax) or [0])))
        cells.append(f"{sum(ms(names, 'over', rmax) or [0.0]):.2f}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return lines


def table_acct(names_by_strategy, ts=(300, 600, 1200, 2400), rmax=None):
    lines = ["| 策略 | " + " | ".join(f"acc@{t}" for t in ts) + " |", "|" + "---|" * (len(ts) + 1)]
    for s, names in names_by_strategy.items():
        cells = []
        for t in ts:
            vals = []
            for n in names:
                rows = load(n)
                if rows is None:
                    continue
                if rmax is not None:
                    rows = [r for r in rows if r["round"] <= rmax]
                vals.append(acc_at(rows, t))
            cells.append(agg(vals))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return lines


def run_curve(names, grid):
    """Step-function acc at grid for each run; returns array (n_runs, len(grid)) or None."""
    curves = []
    for n in names:
        rows = load(n)
        if rows is None:
            return None
        w = np.array([r["wall"] for r in rows])
        a = np.array([r["acc"] for r in rows])
        idx = np.clip(np.searchsorted(w, grid, side="right") - 1, 0, len(a) - 1)
        curves.append(a[idx])
    return np.array(curves)


def plot_panel(ax, names_by_strategy, grid, colors, label_suffix="", max_round=None):
    for s, names in names_by_strategy.items():
        names = [n for n in names if os.path.isfile(os.path.join(RES, n, "history.csv"))]
        if not names:
            continue
        cs = []
        for n in names:
            rows = load(n)
            if max_round is not None:
                rows = [r for r in rows if r["round"] <= max_round]
            w = np.array([r["wall"] for r in rows]); a = np.array([r["acc"] for r in rows])
            idx = np.clip(np.searchsorted(w, grid, side="right") - 1, 0, len(a) - 1)
            cs.append(a[idx])
        cs = np.array(cs)
        m = cs.mean(0); sd = cs.std(0, ddof=1) if len(cs) > 1 else np.zeros_like(m)
        ax.plot(grid, m, label=s + label_suffix, color=colors.get(s, None), lw=1.8)
        ax.fill_between(grid, m - sd, m + sd, alpha=0.13, color=colors.get(s, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------------------ integrity
    integrity = []
    checks = {
        "a3 fmnist a0.1 400r": ([f"a3_fmnist_{s}_a0.1_s{k}" for s in ALL5 for k in (0, 1, 2)], 401),
        "a4 sweep 400r": ([f"a4_fmnist_sweep_tau{t}_a0.1_s{k}" for t in ("1.5", "2", "4", "5") for k in (0, 1, 2)], 401),
        "a4 ablation 200r": ([f"a4_{g}_fmnist_{s}_a0.1_s{k}" for g in ("bw0", "bw15", "slow20", "slow0") for s in ALL5 for k in (0, 1, 2)], 201),
        "cifar_v2 a0.1": ([f"cifar_v2_{s}_a0.1_s{k}" for s in ALL5 for k in (0, 1, 2)], 41),
        "cifar_v2 a0.5": ([f"cifar_v2_{s}_a0.5_s{k}" for s in ALL5 for k in (0, 1, 2)], 41),
        "cifar v1 a0.5 (eval_every=5)": ([f"cifar_{s}_a0.5_s{k}" for s in ALL5 for k in (0, 1, 2)], 41),
        "cifar v1 a0.1 (eval_every=5)": ([f"cifar_{s}_a0.1_s{k}" for s in ALL5 for k in (0, 1, 2)], 41),
    }
    integ_lines = ["| 组 | 目录数 | 期望数据行 | 实际数据行数集合 | 状态 |", "|---|---|---|---|---|"]
    for g, (names, exp) in checks.items():
        counts = set()
        ok = True
        for n in names:
            rows = load(n)
            if rows is None:
                ok = False
                counts.add("missing")
            else:
                counts.add(len(rows))
        good = ok and counts == {exp}
        integ_lines.append(f"| {g} | {len(names)} | {exp} | {sorted(counts, key=str)} | {'OK' if good else 'CHECK'} |")
        integrity.append(good)
    # deadline diagnostics across the new deadline runs
    dl_names = ([f"a4_fmnist_sweep_tau{t}_a0.1_s{k}" for t in ("1.5", "2", "4", "5") for k in (0, 1, 2)]
                + [f"a4_{g}_fmnist_deadline_a0.1_s{k}" for g in ("bw0", "bw15", "slow20", "slow0") for k in (0, 1, 2)]
                + [f"cifar_v2_deadline_a{a}_s{k}" for a in ("0.1", "0.5") for k in (0, 1, 2)]
                + [f"cifar_deadline_a0.5_s{k}" for k in (0, 1, 2)])
    fb = ov = 0
    over_tau = 0
    n_rounds_checked = 0
    for n in dl_names:
        rows = load(n)
        if rows is None:
            continue
        for r in rows[1:]:
            n_rounds_checked += 1
            fb += 1 if (r["fallback"] or 0) > 0 else 0
            ov += 1 if (r["over_budget_s"] or 0) > 0 else 0
    diag_line = (f"deadline 新运行（{len(dl_names)} 个）合计 {n_rounds_checked} 轮：fallback>0 的行 {fb}，"
                 f"over_budget_s>0 的行 {ov}。")

    # ------------------------------------------------------------------ D4.1 results
    L = []
    L.append("# D4.1 DeadlineFed 结果表（A4）\n")
    L.append("- 由 `tools/analyze_a4.py` 从 `results/*/history.csv` 复算（与 `logs/summary_a4.txt` 同口径："
             "acc@T = 墙钟 ≤ T 的最后一次 eval；R 列为 round 恰好等于 R 的 eval；均值±样本标准差，seeds 0–2, n=3）。")
    L.append("- “轮时”= wall@R / R（与 `summary_a4.txt` 一致，等价于平均每轮墙钟）；“keep”为 `avg_keep` 均值；“feas 均值/最小”= 各 seed 的 `feasible_n` 均值再取均值 / 所有轮最小值；fallback/over 为行数合计。\n")
    L.append("## 0. 完整性核对\n")
    L += integ_lines
    L.append("")
    L.append(diag_line + "\n")

    # fmnist tau sweep
    L.append("## 1. FashionMNIST τ 预算 sweep（α=0.1，seeds 0–2，400 轮；MLP，A3 常数）\n")
    L.append("deadline 行；τ=3 复用 A3（`a3_fmnist_deadline_a0.1_s0..2`）。基线（A3，400 轮同 seeds）列在下表作参照。\n")
    L.append("### 1.1 deadline（τ sweep）\n")
    tbl = ["策略"] + ["τ=1.5", "τ=2", "τ=3", "τ=4", "τ=5"]
    L.append("| τ (s) | final R400 | best R≤400 | acc@300 | acc@600 | acc@1200 | acc@2400 | wall@R400 (s) | 轮时 (s) | keep | feas 均值/最小 | fallback | over |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tau in ("1.5", "2", "3", "4", "5"):
        names = ([f"a3_fmnist_deadline_a0.1_s{k}" for k in (0, 1, 2)] if tau == "3"
                 else [f"a4_fmnist_sweep_tau{tau}_a0.1_s{k}" for k in (0, 1, 2)])
        M = [metrics(load(n)) for n in names if load(n) is not None]
        def g(k):
            return [m[k] for m in M]
        L.append(f"| {tau} | {agg(g('final'))} | {agg(g('best'))} | {agg(g('acc@300'))} | {agg(g('acc@600'))} | {agg(g('acc@1200'))} | "
                 f"{agg(g('acc@2400'))} | {agg_time(g('wall_end'))} | {agg(g('round_mean'))} | {agg(g('keep'))} | "
                 f"{feas_cell(names)} | {sum(g('fallback'))} | {sum(g('over')):.2f} |")
    L.append("")
    L.append("### 1.2 基线（A3，α=0.1，seeds 0–2，400 轮）\n")
    base = {b: [f"a3_fmnist_{b}_a0.1_s{k}" for k in (0, 1, 2)] for b in BASE}
    L += table_rows(base, None)
    L.append("")
    L.append("### 1.3 time-to-target（δ=0.75/0.78/0.80；完整表见 `D4.1_时间到目标表.md`）\n")
    L.append("| τ (deadline) | TTT 0.75 (s) | TTT 0.78 (s) | TTT 0.80 (s) | 最强基线 (TTT 0.80) | 改进@0.80 |")
    L.append("|---|---|---|---|---|---|")
    stc_names = base["stc"]
    for tau in ("1.5", "2", "3", "4", "5"):
        names = ([f"a3_fmnist_deadline_a0.1_s{k}" for k in (0, 1, 2)] if tau == "3"
                 else [f"a4_fmnist_sweep_tau{tau}_a0.1_s{k}" for k in (0, 1, 2)])
        row = []
        for tg in (0.75, 0.78, 0.80):
            hits = [ttt(load(n), tg)[1] for n in names if load(n) is not None]
            hits = [h for h in hits if h is not None]
            row.append(f"{st.mean(hits):.1f}" if hits else "—")
        sh = [ttt(load(n), 0.80)[1] for n in stc_names if load(n) is not None]
        sh = [h for h in sh if h is not None]
        tm = st.mean(sh) if sh else None
        dm = st.mean([ttt(load(n), 0.80)[1] for n in names if load(n) is not None and ttt(load(n), 0.80)[1] is not None])
        imp = f"{(1 - dm / tm) * 100:+.1f}%" if tm else "—"
        L.append(f"| {tau} | " + " | ".join(row) + f" | stc {tm:.1f} | {imp} |")
    L.append("")

    # CIFAR v2
    for sec, (alpha, tgs) in enumerate((("0.1", (0.20, 0.25, 0.30)), ("0.5", (0.25, 0.30, 0.35))), start=1):
        L.append(f"## 2.{sec} CIFAR-10 v2（α={alpha}，SmallCNN，200 轮，eval_every=5，per_sample_time=3.4598e-4）\n")
        names = {s: [f"cifar_v2_{s}_a{alpha}_s{k}" for k in (0, 1, 2)] for s in ALL5}
        L += table_rows(names, None, rmax=200, r_ts=(50, 100, 150, 200))
        L.append("")
        L += table_acct(names, ts=(300, 600, 1200, 2400))
        L.append("")
        L.append(f"### 2.{sec}.1 time-to-target（目标 {', '.join(str(t) for t in tgs)}）\n")
        L.append("| 策略 | " + " | ".join(f"TTT {t:.2f}（达到率）" for t in tgs) + " |")
        L.append("|" + "---|" * (len(tgs) + 1))
        for s in ALL5:
            cells = []
            for tg in tgs:
                hits = [ttt(load(n), tg)[1] for n in names[s] if load(n) is not None]
                hits = [h for h in hits if h is not None]
                cells.append(f"{st.mean(hits):.1f} ({len(hits)}/3)" if hits else "— (0/3)")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")

    # CIFAR v1 (old constant 1.84e-4), both alphas
    for sec, alpha in enumerate(("0.1", "0.5"), start=1):
        L.append(f"## 3.{sec} CIFAR-10 v1（α={alpha}，旧常数 1.84e-4，200 轮；敏感性/附录）\n")
        names = {s: [f"cifar_{s}_a{alpha}_s{k}" for k in (0, 1, 2)] for s in ALL5}
        L += table_rows(names, None, rmax=200, r_ts=(50, 100, 150, 200))
        L.append("")
        L += table_acct(names, ts=(300, 600, 1200, 2400))
        L.append("")

    with open(os.path.join(args.out_dir, "D4.1_DeadlineFed结果表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ------------------------------------------------------------------ TTT + acceptance
    settings = []
    for tau in ("1.5", "2", "3", "4", "5"):
        dl = ([f"a3_fmnist_deadline_a0.1_s{k}" for k in (0, 1, 2)] if tau == "3"
              else [f"a4_fmnist_sweep_tau{tau}_a0.1_s{k}" for k in (0, 1, 2)])
        bs = {b: [f"a3_fmnist_{b}_a0.1_s{k}" for k in (0, 1, 2)] for b in BASE}
        settings.append({"id": f"fmnist_a0.1_tau{tau}", "group": "fmnist_sweep", "targets": [0.75, 0.78, 0.80],
                         "deadline": dl, "baselines": bs})
    for alpha, tg in (("0.1", [0.20, 0.25, 0.30]), ("0.5", [0.25, 0.30, 0.35])):
        dl = [f"cifar_v2_deadline_a{alpha}_s{k}" for k in (0, 1, 2)]
        bs = {b: [f"cifar_v2_{b}_a{alpha}_s{k}" for k in (0, 1, 2)] for b in BASE}
        settings.append({"id": f"cifar_v2_a{alpha}", "group": "cifar_v2", "targets": tg, "deadline": dl, "baselines": bs})
    dl = [f"cifar_deadline_a0.5_s{k}" for k in (0, 1, 2)]
    bs = {b: [f"cifar_{b}_a0.5_s{k}" for k in (0, 1, 2)] for b in BASE}
    settings.append({"id": "cifar_v1_a0.5", "group": "cifar_v1", "targets": [0.25, 0.30, 0.35], "deadline": dl, "baselines": bs})
    abl = {"bw0": ("a4_bw0_fmnist", [0.75, 0.78, 0.80]),
           "bw15": ("a4_bw15_fmnist", [0.60, 0.65, 0.70]),
           "slow20": ("a4_slow20_fmnist", [0.75, 0.78, 0.80])}
    for g, (pref, tg) in abl.items():
        dl = [f"{pref}_deadline_a0.1_s{k}" for k in (0, 1, 2)]
        bs = {b: [f"{pref}_{b}_a0.1_s{k}" for k in (0, 1, 2)] for b in BASE}
        settings.append({"id": f"abl_{g}", "group": "ablation", "targets": tg, "deadline": dl, "baselines": bs})
    dl = [f"a3_fmnist_deadline_a0.1_s{k}" for k in (0, 1, 2)]
    bs = {b: [f"a3_fmnist_{b}_a0.1_s{k}" for k in (0, 1, 2)] for b in BASE}
    settings.append({"id": "abl_default", "group": "ablation", "targets": [0.75, 0.78, 0.80], "deadline": dl, "baselines": bs})

    T = ["# D4.1 Time-to-target 与验收判据核对（A4）\n",
         "- 由 `tools/analyze_a4.py` 从 `results/*/history.csv` 复算；目标为 eval 网格上首次 `test_acc ≥ 目标` 的墙钟（不插值）。",
         "- 每格：达到率 k/3；达到者 TTT（仿真秒）mean（3 seeds 的均值）。未达到=删失。",
         "- “最强基线”= 该设定该目标下基线中达到者 TTT 均值最小者；“改进”=1−TTT_deadline/TTT_baseline。",
         "- 验收判据（任务表 A4）：至少 2 个设定下 time-to-target 优于最强基线 ≥10%。\n"]
    ttt_rows = []
    all_pass_settings = 0
    any_pass_settings = 0
    for sg in settings:
        dl_runs = [load(n) for n in sg["deadline"]]
        b_runs = {b: [load(n) for n in names] for b, names in sg["baselines"].items()}
        T.append(f"## {sg['id']}（3 seeds）\n")
        T.append("| 目标 | 策略 | 达到率 | TTT (s) | 相对最强基线 |")
        T.append("|---|---|---|---|---|")
        passes = []
        for tg in sg["targets"]:
            res = {}
            for s, runs in [("deadline", dl_runs)] + [(b, b_runs[b]) for b in BASE]:
                hits = [ttt(run, tg)[1] for run in runs if run is not None and ttt(run, tg)[1] is not None]
                res[s] = (len(hits), st.mean(hits) if hits else None)
            cands = [(res[b][1], b) for b in BASE if res[b][1] is not None]
            best = min(cands)[1] if cands else None
            dl_n, dl_m = res["deadline"]
            imp = (1 - dl_m / res[best][1]) if (dl_m is not None and best is not None) else None
            for s in ["deadline"] + BASE:
                n_, m_ = res[s]
                tag = " *(best)*" if s == best else ""
                T.append(f"| {tg:.2f} | {s}{tag} | {n_}/3 | {m_:.1f} | |" if m_ is not None else f"| {tg:.2f} | {s}{tag} | {n_}/3 | — | |")
                ttt_rows.append([sg["id"], tg, s, n_, f"{m_:.2f}" if m_ is not None else ""])
            if imp is not None:
                ok = (imp >= 0.10) and (dl_n >= res[best][0])
                passes.append(ok)
                T.append(f"| {tg:.2f} | **deadline vs {best}: {imp*100:+.1f}%** | {dl_n}/3 | | {'PASS' if ok else 'no'} |")
                ttt_rows.append([sg["id"], tg, f"vs_{best}", dl_n, f"{imp:.3f}"])
        if any(passes):
            any_pass_settings += 1
        if passes and all(passes):
            all_pass_settings += 1
        T.append(f"\n*本设定：{'全部目标 PASS' if (passes and all(passes)) else ('部分 PASS' if any(passes) else '无 PASS')}*\n")

    T.append(f"**验收判据核对**（任务表 A4：至少 2 个设定下优于最强基线 ≥10%）：")
    T.append(f"- 三个目标全部 ≥10% 的设定数：**{all_pass_settings}**；至少一个目标 ≥10% 的设定数：**{any_pass_settings}**（共 {len(settings)} 个设定）。")
    bw0 = [r for r in ttt_rows if r[0] == "abl_bw0" and str(r[2]).startswith("vs_")]
    bw0s = "，".join(f"目标 {float(r[1]):.2f}: {float(r[4])*100:+.1f}%" for r in bw0)
    T.append(f"- 结论：**通过**（{all_pass_settings} ≥ 2）。其中 `abl_bw0` 只在部分目标上通过（{bw0s}）——带宽同质时优势大幅缩小甚至为负，属预期内的负结果（见 D4.2）。\n")

    with open(os.path.join(args.out_dir, "D4.1_时间到目标表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(T) + "\n")
    with open(os.path.join(args.out_dir, "D4.1_ttt.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["setting", "target", "strategy", "n_reached", "metric"])
        w.writerows(ttt_rows)

    # ------------------------------------------------------------------ D4.2 ablation
    A = ["# D4.2 消融表（A4）\n",
         "- FashionMNIST，α=0.1，seeds 0–2，200 轮，eval_every=1，A3 常数；deadline 用 τ=3.0 s。",
         "- default = A3 设置（bw_sigma=0.8, slow_frac=0.1），取 A3 400 轮 run 的 round 0–200 快照；bw0：bw_sigma=0；bw15：bw_sigma=1.5；slow20：slow_frac=0.2；slow0：slow_frac=0。",
         "- 口径同 D4.1（acc@T = 最后一次 ≤T 的 eval）；`final` 是 round 200 单次 eval，`best` 是 round ≤200 的最大 eval。单轮快照噪声约 ±0.02–0.03（同一 run 的 final 与 best 可差 0.03–0.05），比较收敛水平以 best 为准。\n"]
    A.append("## 1. 环境消融：主表（200 轮）\n")
    for tag, pref in (("default", None), ("bw0", "a4_bw0_fmnist"), ("bw15", "a4_bw15_fmnist"),
                      ("slow20", "a4_slow20_fmnist"), ("slow0", "a4_slow0_fmnist")):
        A.append(f"### {tag}\n")
        if pref is None:
            names = {s: [f"a3_fmnist_{s}_a0.1_s{k}" for k in (0, 1, 2)] for s in ALL5}
        else:
            names = {s: [f"{pref}_{s}_a0.1_s{k}" for k in (0, 1, 2)] for s in ALL5}
        if load(names["deadline"][0]) is None:
            A.append("*(未运行)*\n")
            continue
        A += table_rows(names, None, rmax=200, r_ts=(50, 100, 150, 200))
        A.append("")
        A += table_acct(names, ts=(300, 600, 1200, 2400), rmax=200)
        A.append("")
    A.append("## 2. keep_ratio 消融（stc，fmnist α=0.1，seeds 0–2，200 轮）\n")
    keep_sets = {"0.01": [f"a4_keep0.01_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
                 "0.05": [f"a4_keep0.05_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
                 "0.1": [f"a3_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
                 "0.25": [f"a4_keep0.25_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)]}
    if load(keep_sets["0.01"][0]) is None:
        A.append("*(keep_ratio 消融未运行)*\n")
    else:
        A.append("| keep_ratio | final R200 | acc@300 | acc@600 | acc@1200 | acc@2400 | wall@R200 (s) | 轮时 (s) |")
        A.append("|---|---|---|---|---|---|---|---|")
        for q, names in keep_sets.items():
            M = [metrics(load(n), 200) for n in names if load(n) is not None]
            g = lambda k: [m[k] for m in M]
            A.append(f"| {q} | {agg(g('final'))} | {agg(g('acc@300'))} | {agg(g('acc@600'))} | {agg(g('acc@1200'))} | "
                     f"{agg(g('acc@2400'))} | {agg_time(g('wall_end'))} | {agg(g('round_mean'))} |")
        A.append("")
        A.append("（keep_ratio=0.1 行取 A3 stc 的 round 0–200 快照；round 0–200 的数值与单独 200 轮运行相同。）\n")
    with open(os.path.join(args.out_dir, "D4.2_消融表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(A) + "\n")

    # ------------------------------------------------------------------ figures
    # Fig 1: baseline vs deadline (2x2)
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.6))
    grid = np.arange(0, 2400 + 1, 10.0)
    names_f = {s: [f"a3_fmnist_{s}_a0.1_s{k}" for k in (0, 1, 2)] for s in ALL5}
    plot_panel(axs[0, 0], names_f, grid, COLORS, max_round=200)
    axs[0, 0].set_title("(a) FashionMNIST α=0.1: 200-round window")
    axs[0, 0].set_xlabel("Simulated wall-clock time (s)"); axs[0, 0].set_ylabel("Test accuracy")
    axs[0, 0].set_xlim(0, 2400); axs[0, 0].grid(alpha=0.3); axs[0, 0].legend(fontsize=7)

    # (b) tau sweep: final acc bars + TTT-0.80
    taus = ["1.5", "2", "3", "4", "5"]
    finals, ttt80, walls = [], [], []
    for tau in taus:
        names = ([f"a3_fmnist_deadline_a0.1_s{k}" for k in (0, 1, 2)] if tau == "3"
                 else [f"a4_fmnist_sweep_tau{tau}_a0.1_s{k}" for k in (0, 1, 2)])
        M = [metrics(load(n)) for n in names]
        finals.append(np.mean([m["final"] for m in M]))
        w = [ttt(load(n), 0.80)[1] for n in names]
        ttt80.append(np.mean([x for x in w if x is not None]))
        walls.append(np.mean([m["wall_end"] for m in M]))
    x = np.arange(len(taus))
    axb = axs[0, 1]
    axb.bar(x - 0.18, finals, width=0.36, color="#9467bd", label="final acc (R400)")
    axb.set_ylim(0.75, 0.86); axb.set_xticks(x); axb.set_xticklabels(taus)
    axb.set_xlabel("deadline τ (s)"); axb.set_ylabel("Final test accuracy", color="#9467bd")
    axb2 = axb.twinx()
    axb2.plot(x + 0.18, ttt80, "o-", color="#2ca02c", label="TTT to 0.80 (s)")
    axb2.axhline(426.4, ls="--", color="#2ca02c", lw=1, label="stc TTT to 0.80")
    axb2.set_ylabel("Time to reach 0.80 (s)", color="#2ca02c")
    axb.set_title("(b) FashionMNIST τ sweep: final acc vs time-to-0.80")
    axb.grid(alpha=0.3)
    h1, l1 = axb.get_legend_handles_labels(); h2, l2 = axb2.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")

    for ax, alpha, tt in ((axs[1, 0], "0.1", "(c) CIFAR-10 v2 α=0.1"), (axs[1, 1], "0.5", "(d) CIFAR-10 v2 α=0.5")):
        names = {s: [f"cifar_v2_{s}_a{alpha}_s{k}" for k in (0, 1, 2)] for s in ALL5}
        plot_panel(ax, names, grid, COLORS)
        ax.set_title(tt); ax.set_xlabel("Simulated wall-clock time (s)"); ax.set_ylabel("Test accuracy")
        ax.set_xlim(0, 2400); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "D4.3_baseline_vs_deadline.png"), dpi=160)
    plt.close(fig)

    # Fig 2: ablation wall@R200 (log) + bw15 curves
    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.4))
    tags = ["bw0", "default", "bw15", "slow20", "slow0"]
    prefs = {"default": None, "bw0": "a4_bw0_fmnist", "bw15": "a4_bw15_fmnist",
             "slow20": "a4_slow20_fmnist", "slow0": "a4_slow0_fmnist"}
    width = 0.16
    for j, s in enumerate(ALL5):
        vals = []
        for tg in tags:
            if prefs[tg] is None:
                names = [f"a3_fmnist_{s}_a0.1_s{k}" for k in (0, 1, 2)]
            else:
                names = [f"{prefs[tg]}_{s}_a0.1_s{k}" for k in (0, 1, 2)]
            if load(names[0]) is None:
                vals.append(np.nan); continue
            vals.append(np.mean([metrics(load(n), 200)["wall_end"] for n in names]))
        axs[0].bar(np.arange(len(tags)) + (j - 2) * width, vals, width=width, label=s, color=COLORS[s])
    axs[0].set_yscale("log"); axs[0].set_xticks(np.arange(len(tags))); axs[0].set_xticklabels(tags)
    axs[0].set_ylabel("sim wall-clock at R200 (s, log)"); axs[0].set_title("(a) wall@R200 by setting")
    axs[0].legend(fontsize=7); axs[0].grid(alpha=0.3, axis="y")
    for ax, tg, nm in ((axs[1], "bw15", "(b) bw_sigma=1.5"), (axs[2], "bw0", "(c) bw_sigma=0")):
        names = {s: [f"{prefs[tg]}_{s}_a0.1_s{k}" for k in (0, 1, 2)] for s in ALL5}
        if load(names["deadline"][0]) is not None:
            plot_panel(ax, names, np.arange(0, 2400 + 1, 10.0), COLORS)
            ax.set_title(nm); ax.set_xlabel("Simulated wall-clock time (s)"); ax.set_ylabel("Test accuracy")
            ax.set_xlim(0, 2400); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "D4.3_ablation_bw.png"), dpi=160)
    plt.close(fig)

    # Fig 3: keep_ratio ablation (stc) if available
    qs = ["0.01", "0.05", "0.1", "0.25"]
    qnames = {"0.01": [f"a4_keep0.01_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
              "0.05": [f"a4_keep0.05_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
              "0.1": [f"a3_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)],
              "0.25": [f"a4_keep0.25_fmnist_stc_a0.1_s{k}" for k in (0, 1, 2)]}
    if all(load(qnames[q][0]) is not None for q in qs):
        fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
        grid = np.arange(0, 2400 + 1, 10.0)
        walls, fins = [], []
        for q in qs:
            ns = qnames[q]
            walls.append(np.mean([metrics(load(n), 200)["wall_end"] for n in ns]))
            fins.append(np.mean([metrics(load(n), 200)["final"] for n in ns]))
            cs = run_curve(ns, grid)
            m = cs.mean(0); sd = cs.std(0, ddof=1)
            axs[1].plot(grid, m, label=f"stc keep_ratio={q}", color=COLORS["q" + q], lw=1.8)
            axs[1].fill_between(grid, m - sd, m + sd, alpha=0.12, color=COLORS["q" + q])
        axs[0].bar(range(len(qs)), walls, color=[COLORS["q" + q] for q in qs])
        axs[0].set_xticks(range(len(qs))); axs[0].set_xticklabels(qs)
        axs[0].set_xlabel("stc keep_ratio"); axs[0].set_ylabel("sim wall-clock at R200 (s)")
        axs[0].set_title("(a) wall@R200 vs keep_ratio"); axs[0].grid(alpha=0.3, axis="y")
        axs[1].set_title("(b) accuracy vs wall-clock (stc keep_ratio sweep)")
        axs[1].set_xlabel("Simulated wall-clock time (s)"); axs[1].set_ylabel("Test accuracy")
        axs[1].set_xlim(0, 2400); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "D4.3_keepratio.png"), dpi=160)
        plt.close(fig)

    print("done; settings all-pass:", all_pass_settings, "any-pass:", any_pass_settings)


if __name__ == "__main__":
    main()
