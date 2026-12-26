# Malware behaviour or capture campaign?

Code and results of a validity study of system calls (`strace`), host counters (`sar`) and network flows (PCAP) for IoT malware detection on
[CIC-YNU-IoTMal2026](https://www.unb.ca/cic/datasets/ynu-iot-2026.html). It asks what fused classifiers learn, whether they still work on malware
from a capture campaign they have not seen, and which evaluation choices create apparent gains.

The results of the final pipeline are in `results/v3/` and `results/caos_v3/`. They replace earlier CAOS-IDS results, whose architecture filter had
been fitted on all runs, including the test data.

## Rebuild the tables without the dataset

```bash
python -m venv .venv                       # Python 3.12
.venv/Scripts/python -m pip install -r requirements.txt      # Linux: .venv/bin/python
python src/v3/verify_paper_numbers.py      # recomputes the quoted values from saved predictions; must print "0 mismatches"
python src/figures/make_v3.py              # all tables and numbers.json -> results/v3/paper/
python src/figures/plot_v3_campaign.py     # figures -> results/v3/paper/figures/
python src/figures/plot_v3_timeline.py
python src/figures/plot_v3_workflow.py
python -m pytest src/v3/tests src/caos/tests tests
```

Without the dataset, `make_v3.py` takes the counts of runs and capture days from `results/v3/paper/dataset_facts.json`, and the check skips the run-level
benchmark scores. Tests that need data are skipped. Set `PYTHONIOENCODING=utf-8` on Windows.

## Repeat the experiments

Place the dataset next to this folder, as released:

```
../Dataset/{mipsel,mips,x86}/<arch>/Parquet_Format/{pcap,sar}.parquet
../Dataset/arm/Parquet Format/{pcap,sar}.parquet
../Dataset/mipsel/mipsel/Parquet_Format/strace.parquet    # system calls, run-level comparison
../Dataset/arm/Parquet Format/strace.parquet
../Dataset_IoT23/<capture>.conn.log.labeled        # IoT-23; the first 30 MB of each log were used
data/raw/{mipsel,mips,x86}_{pcap,sar}.parquet      # copies of the first set
```

| Step | Command | Result |
|---|---|---|
| Splits, benchmark (15 models, 10 seeds), feature removal, side experiments, CPU timing | `python src/v3/queue_v3.py` (`--list` shows the jobs, `--smoke` is a short test) | `results/v3/` |
| Statistics per flow and per run | `python src/v3/stats_v3.py --exp fusion_smart` and `--exp baseline` | `results/v3/metrics/stats_*.json` |
| Withheld campaigns | `python src/v3/exp_campaign.py --seeds 42,...,51` | `metrics/campaign_*.json` |
| One row per run; campaign probe | `python src/v3/exp_hashlevel.py models --seeds 42,...,51`; `... probe` | `metrics/hashlevel_*.json` |
| Main result: system calls, host counters and flows, one row per run | `python src/v3/exp_runlevel.py --task all --seeds 42,...,51`; `--task sameday --seeds 42,...,51`; `--task probe` | `metrics/runlevel_*.json` |
| Removal of the most important features | `python src/v3/exp_shap_removal.py --seeds 42,...,51` | `metrics/shap_removal_*.json` |
| September Mirai follow-up | `python src/v3/exp_sep_nosmote.py` | `metrics/sep_factors_*.json` |
| Four-architecture tables | `python src/caos/schema.py --out data/caos_raw/schema_raw.json`, then `python src/caos/build_dataset.py --schema data/caos_raw/schema_raw.json --out-dir data/caos_raw/fused_raw` | `data/caos_raw/` |
| Unseen architectures and families, CAOS-IDS | `python src/v3/caos_v3.py --all`; baselines with `--baselines E3_unseen_x86` etc. | `results/caos_v3/` |
| Intervals and design effect | `python src/v3/caos_v3_post.py` (needs the predictions of the step before) | `results/caos_v3/cluster_eval/` |
| IoT-23 | `python src/caos/iot23_replication.py ../Dataset_IoT23` | `results/caos/iot23/` |

Finished seeds are skipped, so an interrupted run continues. The full set took several days on one laptop (Core i7-14700HX, RTX 4070). The processed splits
need about 35 GB.

## Folders

| Folder | Content |
|---|---|
| `src/` | code, see [`src/README.md`](src/README.md) |
| `results/` | saved results, see [`results/README.md`](results/README.md) |
| `tests/`, `src/*/tests/` | unit tests |
| `config.yaml`, `config_caos_v3.yaml` | settings of the benchmark and of the four-architecture experiments (`config_caos.yaml`: earlier version) |
| `data/` | not included, except the feature schema |

## Main limits

All benign runs were recorded in January 2026 and all malware earlier, so no analysis of this dataset can separate malware detection from recognition of the recording
period for the benign class. The rarer families have few runs. See the limitations section of the paper.

## Data and licence

The code is under the MIT licence. The datasets belong to their creators and are not included; result files contain run identifiers (hashes) of CIC-YNU-IoTMal2026.
Cite the dataset and its paper (Dadkhah et al., 2026, doi:10.1016/j.is.2026.102722) and IoT-23 (doi:10.5281/zenodo.4743746) when using them.
