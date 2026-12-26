# Code

Scripts run from the repository root. `src/*.py` and `src/caos/` are the earlier pipelines, kept unchanged because `src/v3/` imports them.

| File | Purpose |
|---|---|
| **`v3/`** | **final pipeline** |
| `v3/preprocess_v3.py` | split by run, then filters, imputation, scaling and SMOTE fitted on training runs |
| `v3/train_v3.py`, `v3/models_v3.py` | the fifteen models |
| `v3/queue_v3.py` (with `rerun_queue.py`) | runs all benchmark jobs, skips finished ones |
| `v3/stats_v3.py`, `v3/agg_sandbox.py` | means, intervals, Wilcoxon and Holm tests |
| `v3/exp_sandbox.py` | feature removal and one-day family task |
| `v3/exp_campaign.py` | malware of a withheld campaign |
| `v3/exp_hashlevel.py` | one row per run; campaign probe |
| `v3/exp_runlevel.py` | main result: system calls, host counters and flows with one row per run |
| `v3/exp_shap_removal.py`, `v3/exp_sep_nosmote.py` | removal of top features; September Mirai follow-up |
| `v3/caos_v3.py`, `v3/caos_v3_post.py` | unseen architectures and families with an architecture filter fitted without test data |
| `v3/verify_paper_numbers.py` | independent check of the quoted values |
| `v3/queue_helper.py`, `queue_extra.py`, `run_after_queue.py`, `finish_chain.py`, `checkpoint_index.py` | helpers that chained the jobs on one machine |
| **`caos/`** | CAOS-IDS: model, losses, sampler, metrics, cluster bootstrap, IoT-23 (`iot23_replication.py`) |
| **`figures/`** | `make_v3.py` (tables, `numbers.json`), `plot_v3_campaign.py`, `plot_v3_timeline.py`, `plot_v3_workflow.py`; `make_v2.py`: earlier tables |
| `exp*.py`, `shap_xgb.py` | side experiments started by the queue: budgets, scalers, selection, learning curves, tuning |
| `train.py`, `features.py`, `preprocessing.py`, `preprocess_fusion.py`, `models/`, `utils.py` | shared training code, HEFS, model definitions |
