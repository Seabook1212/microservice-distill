# Real-Data Smoke Test Report

Date: 2026-12-05 (Asia/Shanghai). Environment: Intel Mac, Python 3.12, PyTorch 2.2.2, PyG 2.8.1, CPU. Exact dependencies are recorded in `requirements-lock.txt`. The repository was initially empty, with no paper manuscript or existing implementation available. This implementation follows the supplied Teacher specification. All source data remains unchanged.

## Completed stages

Both applications completed the following pipeline: read all local runs and normal-run archives; select the first three valid real-data windows per fault run or normal time group; construct graphs and fit training-set normalization; train for one epoch; save `best.pt`; load the checkpoint in a new process; evaluate test windows using the fixed validation threshold; and output anomaly probabilities, alerts, and service rankings. TT completed two optimizer updates and SN completed one. Full-window training, hyperparameter search, CUDA testing, and reproduction of published results were not performed.

| Application/split | Windows | Positive/negative | Independent injection events | Valid localization windows |
|---|---:|---:|---:|---:|
| TT train | 21 | 15/6 | 5 | 15 |
| TT val | 12 | 6/6 | 2 | 6 |
| TT test | 12 | 6/6 | 2 | 6 |
| SN train | 15 | 6/9 | 4 | 6 |
| SN val | 12 | 3/9 | 2 | 0 |
| SN test | 12 | 3/9 | 2 | 3 |

The complete local source records contain nine fault runs, 81 events, and two normal runs for TT, and four fault runs, 36 events, and three normal runs for SN. The smoke caches cover only nine TT events and eight SN events. Multiple windows cover the same event, so window counts must not be interpreted as independent experimental trials. Fault runs are strictly isolated across splits. Normal data uses non-overlapping time groups, which still retain within-run workload correlations.

TT training root causes are `ts-food`, `ts-user`, `ts-route-plan`, `ts-train`, and `ts-basic` (all with the `-service` suffix), with three windows per service. Validation includes three windows each for `ts-food-map` and `ts-station`; testing includes three each for `ts-preserve` and `ts-auth`. SN training includes three windows each for `text-service` and `post-storage-service`, and testing includes three for `compose-post-service`. All three anomalous SN validation windows refer to `nginx-thrift`, whose service mapping could not be confirmed. Their detection labels remain valid, while localization uses `target=-1`. Validation localization metrics are `null` because their denominator is zero; no service mapping was assumed.

## Test results: pipeline validation only

| Application | Precision | Recall | F1 | PR-AUC(AP) | Fixed threshold | Localization denominator |
|---|---:|---:|---:|---:|---:|---:|
| TT | 1.000 | 1.000 | 1.000 | 1.000 | 0.603068 | 6 |
| SN | 1.000 | 0.667 | 0.800 | 1.000 | 0.446324 | 3 |

| Application/evaluation scope | Top-1 | Top-3 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| TT: all valid anomalous windows | 1.000 | 1.000 | 1.000 | 1.000 |
| TT: detection-gated localization | 1.000 | 1.000 | 1.000 | 1.000 |
| SN: all valid anomalous windows | 0.667 | 0.667 | 1.000 | 0.750 |
| SN: detection-gated localization | 0.667 | 0.667 | 0.667 | 0.667 |

Both localization scopes use the same anomalous windows as their denominator. Missed detections contribute zero to gated MRR. Each test split contains two injection events. Selecting only the earliest windows in each group biases the sample toward faults injected first; TT's perfect scores do not establish generalization. PR-AUC(AP) denotes average precision, not trapezoidal integration.

Training detection/localization losses were 0.65269 / 3.28450 for TT, with 15 valid localization samples, and 0.67966 / 2.60704 for SN, with six valid localization samples. Total CPU forward time was approximately 0.0100 seconds for TT and 0.0078 seconds for SN, each over 12 windows. These timings exclude disk reads and feature construction and are not a rigorous performance benchmark.

## Data audit and limitations

- All metric features have 100% observation coverage. In TT test windows, log-slice coverage is approximately 4.06%, inbound-call coverage 2.80%, and outbound-call coverage 2.16%. In SN test windows, the corresponding values are approximately 33.33%, 80.44%, and 38.19%. These are fractions of service/time-slice pairs with observations, not service failure rates. Per-feature coverage and per-run time ranges are in `tt-audit.json` and `sn-audit.json`.
- SN traces have no usable error/status fields, so observed coverage of inbound/outbound error rates is zero. Missing fields do not imply zero errors. Timeout features are likewise valid only when explicitly marked.
- One of the 45 TT windows has no call edges and still supports training and inference. The maximum message-edge count per window is 20 for TT and 32 for SN. Each window has 27 nodes for TT or 12 for SN, 12 time slices, 34 node input dimensions, and nine edge features.
- Raw exports contain 14901 duplicate trace records for TT and 62515 for SN. Comparing the span ID sets of duplicate traces within each run found zero differences in both datasets (`trace-dedup-audit.json`). Records are deduplicated by `traceID`, and calls are then constructed from cross-service `CHILD_OF` relationships to avoid duplicate client/server counts.
- There are 1246 TT and 537 SN `CHILD_OF` references with missing parent spans. No edges are inferred for them. Both datasets have zero observed direct cross-service calls outside the candidate catalog. Exports include historical traces outside the run interval; these are excluded using corrected completion timestamps. The audit retains both total and in-run call counts.
- Windows discarded before the smoke cutoff: nine boundary windows for TT; 12 boundary windows and four multiple-event windows for SN. These are not discard totals for a full window enumeration. Three SN validation windows have an unmapped single root cause. Every retained window has either a known-normal or fault-injection label. No user-impact labels are available.
- Fields still requiring confirmation: the original collection timezone settings; CPU/network column units and upstream aggregation semantics; and the deployment mapping between SN's `socialnetwork-nginx-thrift-1` and `nginx-web-server`. These names are not automatically treated as aliases. Correlations between normal segments, sparse telemetry, and missing parent spans limit interpretation of the results.

## Commands executed

Dependency installation initially encountered certificate-chain issues and the absence of an Intel Mac PyTorch wheel for the system's Python 3.13. The successful setup commands were:

```bash
/opt/anaconda3/bin/python -m venv --clear .venv
.venv/bin/pip install --cert /etc/ssl/cert.pem -r requirements.txt
.venv/bin/pip freeze > requirements-lock.txt
.venv/bin/python -m pytest -q
```

The following commands were executed separately for `app=tt` and `app=sn`. The two application pipelines ran in separate processes, with preprocessing and training logs redirected to `/tmp/<app>-preprocess.log` and `/tmp/<app>-train.log`:

```bash
.venv/bin/python -m teacher.cli preprocess --config configs/$app.json --cache artifacts/$app-smoke --limit-per-group 3
.venv/bin/python -m teacher.validate artifacts/$app-smoke
.venv/bin/python -m teacher.cli train --config configs/$app.json --cache artifacts/$app-smoke --output artifacts/$app-smoke-model --epochs 1 --device cpu
.venv/bin/python -m teacher.cli evaluate --cache artifacts/$app-smoke --checkpoint artifacts/$app-smoke-model/best.pt --output artifacts/$app-smoke-results --device cpu
```

Final `pytest` result: **5 passed**, with only Python AST deprecation warnings from PyTorch 2.2. All 45 TT and 39 SN cached windows passed integrity validation: no events or telemetry intervals overlap across splits, original/reverse edges align, mixed batches have no cross-graph edges, and training normalization means are consistent. Tests cover finite losses, missing modalities, batches without valid localization labels, candidate masking, causal time boundaries, equivalence of streaming and fixed-window GRU encoding, and detection-gated evaluation denominators.

On a fresh setup, run `bash scripts/smoke.sh` to reproduce the pipeline. Existing caches are not overwritten; use fresh cache directories for another run. Full training commands are in the README: omit the smoke limit and use new directories.

## Deliverables

- `teacher/data.py`: TT/SN adapters, archive extraction without modifying source files, streaming trace parsing, windows and graphs, labels, caching, and normalization.
- `teacher/model.py`: GRU, residual edge-aware GATv2, supervised heads, and output interfaces for future distillation.
- `teacher/cli.py`: preprocessing, training, and evaluation commands, validation thresholds, and checkpoints.
- `teacher/validate.py` and `tests/test_teacher.py`: real-cache integrity checks and tests of core model semantics.
- `configs/tt.json`, `configs/sn.json`, dependency manifests, scripts, and the README.
- `reports/`: this report, complete audits, training histories, evaluation JSON files, and test output.
- `artifacts/{tt,sn}-smoke-model/best.pt`: actual trained checkpoints. `artifacts/{tt,sn}-smoke-results/predictions.json`: all test probabilities and service rankings. Large caches, models, and extracted copies are excluded by `.gitignore`; reports and source code can be tracked in Git.
