==== REAL wall-clock sanity summary (FashionMNIST, alpha=0.1, seeds 0,1,2) ====
measured t_ref (seconds/sample, 10 concurrent single-thread workers): 0.000112511 ; calibration: {"t_ref": 0.00011251088699436694, "intercept": 0.008000776224172728, "median_ct_over_n": 0.00012419185358524307, "n_samples_measured": 120, "ns_min": 21, "ns_max": 1715, "mean_ct": 0.07155348833366589}

strategy | seeds | real round mean (s) | pred round mean (s) | mean abs rel err | median abs rel err | p95 abs rel err | pearson r (round-level) | real total (s) | pred total (s) | rounds real>pred | final acc
|---|---|---|---|---|---|---|---|---|---|---|---|
| fedavg | 3 | 11.730±3.138 | 11.718±3.138 | 0.20%±0.03% | 0.14%±0.00% | 0.54%±0.07% | 1.000±0.000 | 1173.0±313.8 | 1171.8±313.8 | 79±4 | 0.8242±0.0085 |
| stc | 3 | 7.072±1.883 | 7.059±1.882 | 0.34%±0.05% | 0.27%±0.03% | 0.89%±0.12% | 1.000±0.000 | 707.2±188.3 | 705.9±188.2 | 77±7 | 0.8196±0.0117 |
| deadline | 3 | 2.845±0.092 | 2.790±0.099 | 2.03%±0.32% | 1.94%±0.33% | 3.85%±0.60% | 0.941±0.044 | 284.5±9.2 | 279.0±9.9 | 95±5 | 0.8100±0.0059 |

round-level pooled (all seeds of the strategy):
strategy | n rounds | mean real (s) | mean pred (s) | mean signed rel err | mean abs rel err | median abs rel err | p95 abs rel err | max abs rel err
| fedavg | 300 | 11.730 | 11.718 | +0.13% | 0.20% | 0.14% | 0.54% | 1.12% |
| stc | 300 | 7.072 | 7.059 | +0.22% | 0.34% | 0.26% | 0.86% | 2.90% |
| deadline | 300 | 2.845 | 2.790 | +1.98% | 2.03% | 1.94% | 3.86% | 7.87% |
