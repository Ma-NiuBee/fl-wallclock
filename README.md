# When Does Deadline-Aware Federated Learning Pay Off under Wall-Clock Budgets?

Code, per-round training logs, configurations, seeds and audit scripts for the paper
*How Budget and Checkpoint Choices Affect Federated Learning Rankings* (Jinxi Zhang, Dianchi College; ORCID 0009-0002-1588-1034).

The study compares six federated learning strategies on FashionMNIST and CIFAR-10 under two levels of label skew (Dirichlet alpha in {0.1, 0.5}) with five paired seeds. It asks how the apparent ranking depends on the budget (rounds vs modelled wall-clock time), the reported checkpoint (last completed vs retrospective best), the definition of elapsed time, and who is allowed to participate. DeadlineFed is used as a case-study scheduler.

## Repository layout

```
fedsim/                 simulator package: data loading, models, strategies, systems, simulator
run_experiment.py       CLI entry point for one simulation run (writes results/<run>/history.csv)
run_*.ps1               PowerShell launch scripts used to generate the result groups
tools/                  analysis, plotting, timing-calibration and verification scripts
  make_manuscript_assets_v03b.py   builds Tables 1-6/S1, Figure 5 data and spot-check JSON from raw logs
  make_manuscript_figs.py, make_manuscript_figs_v03.py   Figure 1, 2, 3/5 renderers
  analyze_rankings.py, analyze_oort.py, analyze_sanity.py, analyze_a3.py, analyze_a4.py
  calibrate_timing.py, real_clock_sanity.py, verify_b1_v03.py, test_oort.py, test_strategies.py
results/                original FMNIST runs, clean CIFAR-P1 runs, Oort runs, CIFAR/E1/E3 runs,
                        budget sweeps and bandwidth ablations (332 run folders, history.csv per run)
results_v03/            extended runs: FMNIST DeadlineFed at 900-round cap (v03_a3_fmnist_deadline_*),
                        mechanism/participation variants (v03_mech_*) and FMNIST Oort
results_sanity/         ten-run single-host timing check (FedAvg, STC, DeadlineFed x 3 seeds; 100 rounds each)
calibration/            timing calibration inputs/outputs used by the simulator
figures/, plots/        intermediate and final figure files
outputs/                manuscript_figs (Figures 1 and 4, PNG+PDF), oort_analysis, sanity_analysis
tex/, audit/            LaTeX source, references, generated tables, audit and rebuild scripts
```

Raw datasets are **not** included; they are downloaded on first use by `torchvision` into `--data_dir` (default `data/`).

## Requirements and quick checks

- Python 3.10+ (tested on 3.10.11), CPU-only single host.
- `pip install -r requirements.txt` (torch>=2.2, torchvision>=0.17, numpy, scipy, matplotlib).

```powershell
# deterministic simulator smoke test (short run, writes a demo dir under results_demo unless overridden)
python tools/smoke_test.py

# verify that the stored logs reproduce every number quoted in the paper (no GPU, ~seconds)
python audit/consistency_check.py

# rebuild Tables 1-6 and supplementary Table S1 and spot checks from the raw CSV logs
python tools/make_manuscript_assets_v03b.py
# -> manuscript_assets_v03b/ (Manuscript_tables_*.md/.tex, fig2_kendall_tau.*, source_data_*.csv, recomputed_checks*.json)

# individual run
python run_experiment.py --dataset fmnist --strategy deadline --alpha 0.1 --seed 0 `
    --rounds 400 --time_budget 3.0 --data_dir data --out_dir results --out_name my_run
```

The simulator (training, communication and aggregation) runs on the local CPU/GPU and uses a deterministic timing model for each round; all deadlines in the main experiments are three modelled seconds. Seed-controlled results should be bit-identical on the same environment.

## Canonical runs used in the manuscript

| Purpose | Where |
|---|---|
| FashionMNIST main, 5 strategies x 2 alpha x 5 seeds, 400 rounds (cap) | `results/a3_fmnist_{fedavg,fedprox,stc,poc,deadline}_a{0.1,0.5}_s{0..4}` |
| FashionMNIST DeadlineFed extended to a 900-round cap (2400 s coverage) | `results_v03/v03_a3_fmnist_deadline_a{0.1,0.5}_s{0..4}_r900` |
| CIFAR-10 clean protocol P1, 5 strategies x 2 alpha x 5 seeds | `results/cifar_e1_{strategy}_a{...}_s{...}` |
| Adapted Oort-style, CIFAR-10 (109 rounds) | `results/cifar_e3_oort_a{0.1,0.5}_s{0..4}` |
| Adapted Oort-style, FashionMNIST (2400 s coverage) | `results_v03/v03_oort_fmnist_a0.1_s1_r480` and the `oort_fmnist_a*_s*` folders under `results/` |
| Deadline budget sweep tau in {1.5,2,4,5} s + default tau=3 s; bandwidth ablations (sigma_b=0, 1.5; slow client fraction 0, 0.2); keep-ratio ablations | `results/a4_*` |
| Participation mechanism variants (fixed upload 0.001, random feasible set) and FMNIST Oort compatibility | `results_v03/v03_mech_*`, `results/` Oort folders |
| Single-host real-process timing sanity (9 runs x 100 rounds + reports) | `results_sanity/`, `outputs/sanity_analysis/`, `outputs/real_clock_sanity_report.{md,json}` |
| Timing calibration inputs | `calibration/` |
| Adapted Oort analysis outputs | `outputs/oort_analysis/` |
| Figures 1 and 4 (six strategies on rounds vs modelled time) | `outputs/manuscript_figs/` |

## Reading conventions (important)

- **acc@R**: retrospective maximum test accuracy within the first R rounds (`best@R`); used for Table 1 only.
- **acc@T (step / last-checkpoint)**: test accuracy of the last logged round with modelled wall-clock <= T; no interpolation. If a run ends before T (its round cap is reached), the final accuracy is carried forward and the cell is marked censored. Table 2 and all main claims use this rule.
- **best@T**: retrospective maximum within T (supplementary Table S1), shown to reverse conclusions in some comparisons.
- **Paired differences** (Table 3) are baseline minus DeadlineFed at matched wall-clock budgets, over the same five seeds; positive means the baseline is better. Signs in the paper use unrounded values.
- **TTT(x)** (Table 4): first simulated round whose test accuracy is at least x (step evaluation), reported as mean +/- sample s.d. over seeds; all seeds reach the thresholds reported.
- **Rank correlations** (Figure 2, Rank audit 1): Kendall tau_b between the five original methods. FedAvg and FedProx are an exact tie in some orderings on the time axis; tied pairs count 1/2 in tau_b. B/S = best within R=100 vs step@T, L/S = last@R=100 vs step@T, B/B = best vs best.
- **Adapted Oort-style**: an adaptation of Oort's guided participant selection to this simulator with dense payloads and FedAvg aggregation; it is not the authors' original code. The four other baselines are FedAvg (uniform client sampling, with replacement), FedProx (mu=0.1), a top-k + error-feedback STC variant (uniform sampling, 10% upload), and Power-of-Choice (highest mean proxy loss among 20 random candidates). All use sample-weighted aggregation.
- **Modelled time**: per-round time = max over selected clients of compute + downlink + upload under a calibrated linear-to-bandwidth model; selection/proxy-scoring costs are excluded from the simulator's wall-clock accounting, as stated in the paper. The single-host timing check includes proxy scoring, dispatch and worker execution inside its stopwatch, which explains why 34 of 300 measured DeadlineFed rounds slightly exceeded 3 s.

## Reproducing the checks

1. `python audit/consistency_check.py` re-reads `results/`, `results_v03/`, `results_sanity/`, `calibration/` and `outputs/` and asserts the headline numbers (120 trajectories, 47,170 rounds, 240 first-hit values, rank coefficients, coverage, leave-one-out, paired timing gaps, 300-round measured-check stats). It is the fastest end-to-end verification.
2. `python tools/make_manuscript_assets_v03b.py` regenerates Tables 1-6 and Table S1 plus `recomputed_checks*.json` from the raw `history.csv` files and compares them with the reported values (`recomputed_checks.json` stores the spot checks). It uses only numpy/pandas-free standard library plus matplotlib for Figure 2.
3. `python tools/analyze_sanity.py` and `python tools/analyze_oort.py` regenerate the Oort and timing-check summaries under `outputs/`.
4. `python tools/verify_b1_v03.py` and the scripts under `audit/rebuilt/` regenerate the Kendall/tie/leave-one-out audits. `audit/b2/` holds the second formal review of the B2 revision; some audit scripts there record author-side paths as provenance and are not required for reproduction.

## Licensing and citation

- **Code** (`fedsim/`, `tools/`, `run_*.py`, `run_*.ps1`, `audit/*.py`): MIT License, see `LICENSE`.
- **Manuscript text, figures, tables and derived result files** (`tex/`, `plots/`, `figures/`, `outputs/`, `results*/`, `calibration/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-CC-BY-4.0.txt`.
- Raw Fashion-MNIST and CIFAR-10 datasets are **not** distributed here; they remain under their original terms and are downloaded from their distributors at runtime.

## Archiving and DOI

- **Zenodo concept DOI (all versions):** [10.5281/zenodo.25736611](https://doi.org/10.5281/zenodo.25736611)
- **Archived version DOIs:** v0.4.1 — [10.5281/zenodo.25736613](https://doi.org/10.5281/zenodo.25736613); v0.4.2 — [10.5281/zenodo.25736653](https://doi.org/10.5281/zenodo.25736653); v0.4.3 — [10.5281/zenodo.25736670](https://doi.org/10.5281/zenodo.25736670); v0.4.4 (final submission snapshot) — [10.5281/zenodo.25737080](https://doi.org/10.5281/zenodo.25737080). All were created automatically from GitHub releases via the Zenodo–GitHub integration.
- The manuscript in `tex/` (v0.4.4) states the data availability as this public GitHub repository plus the Zenodo concept DOI (all versions).
- **Submission package (v0.4.4):** the compiled manuscript, LaTeX source archive, cover letter, highlights and the reference-verification note are in `outputs/submission_PE_v0.4.4_2026-12-29/`.

**Research-data revision note (v0.4.4, 2026-12-29).** Relative to the v0.4.3 archived snapshot, v0.4.4 applies textual corrections requested by external reviews: one abstract sentence on the 1200-second gap to adapted Oort is made precise on both datasets and skew levels; 30 duplicated trailing periods in paragraph headings are removed; the competing-interest heading and funding sentence follow Elsevier's standard wording; an AI-assisted implementation and verification paragraph is added to Section 5.1; and the cover letter is unified to first-person singular. No numerical result, table value, figure data, citation key, or empirical claim was changed; the manuscript remains 41 pages.

If you use the code, logs or derived results, please cite the underlying manuscript and the archived release.

Contact: Jinxi Zhang, Dianchi College, Kunming, Yunnan, China. Email 1713986259@qq.com. ORCID https://orcid.org/0009-0002-1588-1034.
