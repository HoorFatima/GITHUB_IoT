# Results

| Folder | Content | Used in the paper |
|---|---|---|
| `v3/paper/` | generated tables, `numbers.json`, figures | all values |
| `v3/checkpoints/<experiment>/<model>/` | predictions and scores per seed; `fusion_smart`: fused benchmark, `baseline`: flows alone | yes |
| `v3/metrics/` | one JSON per experiment and seed, and `stats_*.json` | yes |
| `v3/sandbox_preds/` | predictions of the feature-removal and one-day tests | yes |
| `v3_cpu_timing_fixed/` | CPU timing, three seeds | yes |
| `caos_v3/` | unseen architectures and families, ten seeds; `cluster_eval/`: run-level intervals and design effect | yes |
| `caos/` | earlier CAOS-IDS runs, five seeds, filter fitted on all runs | only for the effect of the filter, and IoT-23 |
| `v2/checkpoints/fusion_smart/` | earlier benchmark, filters fitted on all rows | only for the effect of the correction |

The CAOS prediction dumps (about 1.8 GB) are not included.
