"""Summarize A4 FashionMNIST deadline-budget sweep and environment ablations.

Outputs (UTF-8) to logs/summary_a4.txt by default.
"""
import argparse
import csv
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    path = os.path.join(RES, name, "history.csv")
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("round", "") != ""]
    return [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()} for r in rows]


def acc_at(rows, t):
    sel = [r for r in rows if r["wall_time_s"] <= t]
    if not sel:
        return None
    return sel[-1]["test_acc"]


def metrics(rows):
    data = [r for r in rows if r["round"] >= 1]
    feas = [r["feasible_n"] for r in data if r.get("feasible_n") is not None]
    return {
        "final": rows[-1]["test_acc"],
        "r100": next((r["test_acc"] for r in rows if r["round"] == 100), None),
        "wall_end": rows[-1]["wall_time_s"],
        "round_mean": st.mean(r["round_time_s"] for r in data),
        "nsel": st.mean(r["n_selected"] for r in data),
        "keep": st.mean(r["avg_keep"] for r in data),
        "feas_mean": st.mean(feas) if feas else None,
        "feas_min": min(feas) if feas else None,
        "fallback": sum(int(r["fallback"] or 0) for r in data),
        "over": sum(r["over_budget_s"] or 0.0 for r in data),
        **{f"acc@{t}": acc_at(rows, t) for t in (300, 600, 1200, 2400)},
    }


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{st.mean(vals):.4f}±{st.stdev(vals):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "summary_a4.txt"))
    args = ap.parse_args()
    lines = []
    p = lines.append

    # ---- sweep ----
    p("==== A4-1 FashionMNIST deadline time_budget sweep (alpha=0.1, seeds 0-2, 400 rounds) ====")
    p("tau=3 rows are REUSED from A3 results (a3_fmnist_deadline_a0.1_s0..2); tau=1.5/2/4/5 from a4_fmnist_sweep_tau*.")
    p("strategy | tau | final R400 | acc@300 | acc@600 | acc@1200 | acc@2400 | wall@R400 (s) | mean round (s) | n_sel | keep | feas(mean/min) | fallback | over")
    for tau in ("1.5", "2", "3", "4", "5"):
        ms = []
        for s in (0, 1, 2):
            name = (f"a3_fmnist_deadline_a0.1_s{s}" if tau == "3"
                    else f"a4_fmnist_sweep_tau{tau}_a0.1_s{s}")
            ms.append(metrics(load(name)))
        key = lambda k: [m[k] for m in ms]
        p(f"deadline | {tau} | {agg(key('final'))} | {agg(key('acc@300'))} | {agg(key('acc@600'))} | "
          f"{agg(key('acc@1200'))} | {agg(key('acc@2400'))} | {agg(key('wall_end'))} | {agg(key('round_mean'))} | "
          f"{agg(key('nsel'))} | {agg(key('keep'))} | {agg(key('feas_mean'))}/{agg(key('feas_min'))} | "
          f"{sum(m['fallback'] for m in ms)} | {sum(m['over'] for m in ms):.3f}")
    p("")
    p("per-seed detail (sweep):")
    for tau in ("1.5", "2", "3", "4", "5"):
        for s in (0, 1, 2):
            name = (f"a3_fmnist_deadline_a0.1_s{s}" if tau == "3"
                    else f"a4_fmnist_sweep_tau{tau}_a0.1_s{s}")
            m = metrics(load(name))
            p(f"  tau={tau} s{s}: final={m['final']:.4f} acc@600={m['acc@600']:.4f} acc@2400={m['acc@2400']:.4f} "
              f"wall@R400={m['wall_end']:.1f} round={m['round_mean']:.3f} n_sel={m['nsel']:.2f} keep={m['keep']:.3f} "
              f"feas_min={m['feas_min']} fallback={m['fallback']} over={m['over']:.3f}")

    # ---- ablation ----
    p("")
    p("==== A4-2 FashionMNIST environment ablations (alpha=0.1, seeds 0-2, 200 rounds, deadline tau=3.0) ====")
    p("settings: default = A3 settings (bw_sigma=0.8, slow_frac=0.1); bw0 = bw_sigma 0.0; bw15 = bw_sigma 1.5; slow20 = slow_frac 0.2.")
    p("default rows are taken at round 200 from a3_fmnist_*_a0.1_s0..2 (400-round runs, eval_every=1).")
    p("setting | strategy | final R200 | wall@R200 (s) | mean round (s) | n_sel | keep | feas(mean/min) | fallback")
    strategies = ("fedavg", "fedprox", "stc", "poc", "deadline")
    for tag in ("default", "bw0", "bw15", "slow20"):
        for strat in strategies:
            ms = []
            for s in (0, 1, 2):
                if tag == "default":
                    rows = [r for r in load(f"a3_fmnist_{strat}_a0.1_s{s}") if r["round"] <= 200]
                else:
                    rows = load(f"a4_{tag}_fmnist_{strat}_a0.1_s{s}")
                assert rows[-1]["round"] == 200, (tag, strat, s, rows[-1]["round"])
                ms.append(metrics(rows))
            key = lambda k: [m[k] for m in ms]
            p(f"{tag} | {strat} | {agg(key('final'))} | {agg(key('wall_end'))} | {agg(key('round_mean'))} | "
              f"{agg(key('nsel'))} | {agg(key('keep'))} | {agg(key('feas_mean'))}/{agg(key('feas_min'))} | "
              f"{sum(m['fallback'] for m in ms)}")
    p("")
    p("acc@T for ablations (T simulated seconds; 'end' = all seeds ended before T, right-censored):")
    p("setting | strategy | acc@300 | acc@600 | acc@1200 | acc@2400")
    for tag in ("bw0", "bw15", "slow20"):
        for strat in strategies:
            ms = []
            for s in (0, 1, 2):
                rows = load(f"a4_{tag}_fmnist_{strat}_a0.1_s{s}")
                ms.append(metrics(rows))
            key = lambda k: [m[k] for m in ms]
            p(f"{tag} | {strat} | {agg(key('acc@300'))} | {agg(key('acc@600'))} | {agg(key('acc@1200'))} | {agg(key('acc@2400'))}")

    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
