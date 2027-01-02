# Trace-Aware Graph Teacher

A standalone implementation of the first-stage Teacher for system-level anomaly detection and service-level root cause localization. It combines a shared unidirectional GRU with edge-aware PyG GATv2 layers. The implementation follows the supplied model specification; no paper manuscript or pre-existing implementation was available in the initial repository, so it does not claim to reproduce published results.

## Installation and usage

Use Python 3.12 for a new environment. The current NumPy requirement supports Python 3.11 and 3.12. Install a CPU or CUDA build of PyTorch for your platform using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install project dependencies. The GRU and GATv2 model uses the base [PyTorch Geometric installation](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html) with no optional PyG extensions.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
# Run each application independently. Override configured paths with --data-root.
for app in tt sn; do
  .venv/bin/python -m teacher.cli preprocess --config configs/$app.json --cache artifacts/$app
  .venv/bin/python -m teacher.validate artifacts/$app
  .venv/bin/python -m teacher.cli train --config configs/$app.json --cache artifacts/$app --output artifacts/$app-model --device auto
  .venv/bin/python -m teacher.cli evaluate --cache artifacts/$app --checkpoint artifacts/$app-model/best.pt --output artifacts/$app-results
done
```

Use `requirements.txt` to install only runtime dependencies. Use `requirements-dev.txt` to also install pytest.

To store new experiment caches on another disk, write its absolute directory path to
`.cache-root` in this checkout (ignored by Git). For example, run
`printf '%s\n' /mnt/nvme_fast/fan/experiment/cache > .cache-root` on the server.
`DISTILL_CACHE_ROOT` overrides the file for a single job. Set it to an empty string
to use local storage for new caches. Preprocessing creates a separate directory
for each fresh cache under the configured root and links it at the original
`artifacts/` path. Existing directories and paths outside this project's `artifacts/`
keep their original location. Keep using `--source` or `CACHE_DIR` to select prepared inputs.
Removing a run directory only removes its links. Check the target with `readlink -f`
before cleaning up unused external caches.

Preprocessing and cache loading run on the CPU. Training and evaluation default to `--device auto`, which selects CUDA if PyTorch can access a GPU and otherwise selects CPU. Both commands print the selected device. Use `--device cuda` to require a GPU, or `--device cpu` to force CPU. Check CUDA from the same shell or job that will run training.

```bash
nvidia-smi
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
DEVICE=cuda bash scripts/smoke.sh
```

For smoke tests, use fresh cache directories such as `artifacts/tt-smoke` and `artifacts/sn-smoke`, add `--limit-per-group 3` to preprocessing, and add `--epochs 1` to training. This selects only the first three valid windows from each fault run or normal time group. Smoke tests verify the execution pipeline and do not establish model performance. Preprocessing refuses to overwrite an existing manifest; use a new cache directory when changing configuration. Training evaluates each epoch and selects the checkpoint with the highest validation F1. The threshold maximizing validation F1 for that epoch is saved with the checkpoint and remains fixed during testing.

## Local datasets and documented assumptions

Both dataset roots contain `data/<APP>.<start-and-end-time>/metrics/<service>.csv`, `logs.json`, and `spans.json`, with a corresponding `<APP>.fault-<start-and-end-time>.json` alongside each run directory. These are telemetry exports organized by collection run: metrics have already been aggregated to one-second records, logs remain strings, and traces use the Jaeger format. They are not ready-made model windows. Runs in `no fault/` are stored as `.tar.xz` archives with accompanying JSON records explicitly containing `faults: []`; only these runs supply normal negative samples. Source files remain unchanged. Archives are extracted into the cache's `extracted/` directory using the safe tar extraction filter.

| Field | TrainTicket (TT) | SocialNetwork (SN) | Handling |
|---|---|---|---|
| Service catalog | 27 metric CSV filenames | 12 metric CSV filenames | Align with log keys and trace `processes.serviceName`; assign stable IDs in sorted order |
| Injected instance | `dockercomposemanifests_<service>_<n>` | `socialnetwork-<service>-<n>` | Separate adapters strip the identifiable prefixes and suffixes |
| Fault record | `start/end`, `faults[].name/start/duration/fault` | Same fields | End time is `start + duration`; records are used only for labels and splitting |
| Log timestamp | `2022-04-18 02:26:20.677` | `[2022-Apr-17 10:12:50.490796]` | Separate timestamp parsers; count log levels and optionally model masked event templates |
| Trace | `traceID/spanID/references/processID/processes` | Same fields; `span.kind` and status are often absent | Recover direct cross-service parent-child relationships using `CHILD_OF` |
| Metrics | `timestamp` plus seven columns | Same fields | Average finite values within each five-second slice and retain per-feature observation masks |

The metric columns are `cpu_usage_system`, `cpu_usage_total`, `cpu_usage_user`, `memory_usage`, `memory_working_set`, `rx_bytes`, and `tx_bytes`. Local values decrease over time and include repeated samples, so the exported columns are not treated as cumulative counters to be differenced again. The implementation averages their existing sampled values. The original units and upstream aggregation semantics of the CPU and network columns are not documented in the supplied data; these features are not presented as precisely defined utilization or byte-rate measurements. Logs have no template field. Both log modes retain total logs and ERROR/WARN/INFO counts. The Drain/Hawkes mode also derives template intensities from log events.

**Time alignment:** the configuration preserves the numeric timestamps of metrics and fault records. Trace `startTime` and `duration` are converted from microseconds to seconds, and the resulting completion timestamps are shifted by -28800 seconds. Log strings are parsed as UTC numeric timestamps and then shifted by -28800 seconds. This is a relative alignment convention for these exports, not a claim that the recorded epoch values correctly represent UTC. Evidence from local files:

- In TT run `2022-04-18T102520...`, the fault record starts at `1650219920.520940` and metrics start at `1650219920`. The first log, `2022-04-18 02:26:20.677`, aligns to approximately 60 seconds after the run starts under this correction.
- In SN run `2022-04-17T181245...`, metrics start at `1650161565`. The log timestamp `2022-Apr-17 10:12:50...` aligns to approximately five seconds after the run starts.
- Directory timestamps are 16 hours ahead of the numeric reference axis when displayed as UTC. For each run, `audit.json` records metric ranges, sampling intervals, and corrected log/call ranges. Preprocessing fails if trace times do not overlap the run at all. The original collection timezone configuration still requires confirmation from the dataset authors.

The [official Eadro repository](https://github.com/BEbillionaireUSD/Eadro) links to the ICSE 2023 dataset and preprocessing code. No official train/validation/test manifest accompanied the local data. Upstream `align.py` shuffles generated windows. Both protocols in this project assign time blocks before generating windows and keep fault runs intact.

## Windows, labels, and leakage prevention

Defaults are a 60-second lookback window, five-second slices, and a 30-second stride. The local one-second metric records support this granularity. Intervals use `(start, end]`, and every feature must be available by the end of its slice. Only completed spans contribute statistics; spans ending after a window are excluded from its latency features. Both parent and child spans must be present to establish a call. Missing relationships are not inferred.

In the default `run` protocol, fault runs are split chronologically by start time using a 60/20/20 allocation, with at least one validation run. Each run and all its events belong to a single split. Normal runs are divided into non-overlapping 60/20/20 time segments, with every window fully contained in its segment. TT has only two independent normal runs, so three splits cannot each receive separate normal runs. Normal segments therefore retain within-run workload correlations, and results should not be interpreted as strict generalization across independent normal runs. The manifest preserves each window's run, timestamps, split, and event IDs.

By default, a positive window must lie entirely within one injection event (`positive_overlap=1`); the minimum overlap fraction is configurable. Boundary windows below the required overlap, windows touching multiple events, and fault gaps/recovery intervals are discarded rather than labeled normal. No user-impact labels are available: detection labels mean only that a system window occurs during fault injection. Positive windows with an unmapped single root cause still contribute to detection, with `target=-1`. Windows touching multiple events are discarded and counted because their labels are ambiguous.

Metric, log, and trace inputs exclude fault types, injected-instance names, and event IDs. Messages with identifiable injection keywords are excluded before counting or fitting templates, and counted in the audit. By default, apply signed `log1p`, then scale using means and standard deviations from observed values in cached training windows. Missing values are set to zero, and masks are not scaled.

The service catalog comes from the full set of exported service identifiers, rather than root cause labels. Every catalog service remains a localization candidate, including nodes without call edges. Empty log/trace slices lack collector heartbeats, so they are treated as unknown rather than reliable zeros. Observed zero errors and missing error fields have different masks. Missing `error`/status fields do not imply a zero error rate. Without an explicit timeout marker, `timeout_observed=0`; high latency alone is not classified as a timeout.

## Model and output contract

- Node input `x=[N,T,2F]`: 17 base values (seven metrics, four log counts, and three trace features for each of inbound and outbound calls), followed by any Hawkes channels. The second half holds one mask per feature. The feature order is in cache metadata. Service and edge statistics are stored separately.
- Original calls `original_edge_index=[2,E_call]`: caller to callee. Each cross-service `CHILD_OF` relationship is counted once. Parent-child client/server relationships within the same service do not add edges, and `operationName` is not used to guess calls.
- Message edges `edge_index=[2,E]`: by default, `E=2*E_call`. Edge attributes `edge_attr=[E,9]` contain `log1p(count/mean_ms/p50_ms/p95_ms)`, `error_rate`, `timeout_rate`, their two observation masks, and direction (+1 or -1). Setting `bidirectional=false` retains only the original direction. For each original edge, the manifest stores a call count and one trace/child/parent evidence example. Only cross-service calls within the candidate catalog are counted.
- Encoder: FFN, shared unidirectional GRU (hidden size 64), then two GATv2 layers (four heads, explicit `edge_attr`, `concat=false`) with residual connections and LayerNorm, producing `h_teacher=[N,64]`. There are no implicit self-loops; residual connections preserve isolated nodes' own information.
- Heads: a detection MLP after concatenated mean/max pooling, and a localization MLP shared across services. The loss is `BCE + lambda_loc * CE`. CE applies only to ground-truth anomalous windows whose root cause is included in the candidate mask. Batches without valid localization labels still backpropagate detection loss.
- `Teacher.forward(batch)` returns `h_local`, `h_teacher`, `detection_logits`, `localization_logits`, `node_to_window`, `service_id`, `window_ids`, and `original_edge_index`. PyG offsets both original and message edge indices during batching while keeping windows isolated.
- `Teacher.step([N,F], hidden)` supports single-slice streaming encoding. Default `forward` resets the hidden state for each window. Carrying hidden state across windows has not been evaluated; callers must define reset rules and the history covered by that state.

## Evaluation and caching

Detection reports window-level Precision, Recall, F1, and PR-AUC using the average precision definition (`pr_auc_ap`). Localization Top-1/3/5 and MRR use all anomalous test windows with valid root cause labels as their denominator. `gated_topK` and `gated_mrr` use the same denominator and additionally require a detection alert. Independent fault event counts are reported separately. `predictions.json` contains anomaly probabilities, full service rankings, `alert`, and `top_k` results returned only for alerted windows.

Traces are streamed per run with `ijson`, parsing one trace at a time. Metrics and extracted call statistics are held for one run at a time, rather than loading all raw telemetry. Logs are read one service array at a time. Per-window `.pt` files are loaded lazily. Metadata stores configuration and normalization parameters; the audit stores coverage and label statistics. Very large individual runs may require further sharding. This version records model forward time and peak CUDA memory, but does not provide a complete loading/feature-construction benchmark. Checkpoints include weights, model configuration, normalization parameters, service mappings, and the threshold. Load only trusted local checkpoints and caches.

See the [smoke test report](reports/SMOKE_REPORT.md) for historical execution results. Run `bash scripts/smoke.sh` to smoke-test both applications on CPU, or `bash scripts/smoke.sh sn` for SocialNetwork alone. Each run writes to a new directory under `artifacts/` after the unit tests pass. Set `PYTHON_BIN` to use a different Python interpreter. `requirements-lock.txt` captures the dependencies used on Intel Mac/Python 3.12 for reproduction on that platform.

Run `bash scripts/train_tt.sh` for full-window TrainTicket training and testing, or `bash scripts/train_sn.sh` for SocialNetwork. The scripts use the configured epoch count and select the device automatically. Set `DEVICE=cpu` or `DEVICE=cuda` to select a device, `EPOCHS` to override the epoch count, or `CACHE_DIR` to reuse a full-window cache. Each run saves the validation-selected checkpoint, training history, test predictions, and evaluation report in a new directory under `artifacts/`.

Set `PROTOCOL=eadro` to use a 10-second window, one-second slices and a one-second stride. This protocol follows the temporal 60/40 development/test design described in [Eadro §V-A](https://zbchern.github.io/papers/icse23c.pdf#page=7). The earliest approximately 60% of the fault runs form development, with its final runs held out for validation. The remaining runs form test. Allocation is rounded to whole fault runs, with at least one run per split. Each known normal run is divided into time blocks of 48% train, 12% validation and 40% test. Windows stay inside their assigned block and only complete single-fault windows receive positive labels by default. The local labels and validation holdout make this a temporal adaptation of the paper's protocol.

This replaces the historical randomized-window `eadro` protocol. Rebuild caches and train new checkpoints before comparing against the new split. Cache loaders reject the old randomized `eadro` metadata. The original `run` caches continue to work. The validator checks event isolation and interval overlap for both protocols. Keep result tables separate by protocol and feature mode.

By default the `eadro` protocol includes Drain/Hawkes features. For a matched log baseline, set `LOG_FEATURES=levels` in the scripts or pass `--log-features levels` to preprocessing. Set `--log-features drain_hawkes` to enable the same features with the `run` protocol. The scripts use the existing data paths in `configs/tt.json` and `configs/sn.json`.

```bash
PROTOCOL=eadro STATIC_TOPOLOGY=1 CONTEXT_LOCALIZATION=1 bash scripts/train_tt.sh
PROTOCOL=eadro CONTEXT_LOCALIZATION=1 bash scripts/train_sn.sh
```

For local paths, pass `--data-root` to `teacher.cli preprocess` and use the train/evaluate commands above with the new cache path. For a short Drain/Hawkes run, `--limit-per-group 150` covered usable training logs in the local exports. A smaller prefix may contain no logs.

### Validation false-positive budget

Set `MAX_VALIDATION_FPR=0.01` in `scripts/train_tt.sh` to recalibrate the selected checkpoint on validation windows before testing. The budget applies to normal windows in validation. Tied scores at the cutoff are rejected if accepting them would exceed the budget. The calibrated threshold is saved in a separate checkpoint and tested as-is. To recalibrate existing runs without training, pass their directories to `scripts/calibrate_teacher.sh` with the same environment variable.

For Eadro comparisons, `DEV_VAL_FOLD` selects the one-based chronological fault run to hold out from development. TT has five development fault runs. Each fold refits preprocessing and trains on the other four. The held-out test runs and the normal-data time blocks are fixed across folds. Recalibrate each fold's selected checkpoint separately, since thresholds depend on the model. The original TT runs already used the fifth development fault run for validation.

To compare against a completed Eadro `upstream-random` experiment, set `PROTOCOL=eadro EADRO_WINDOW_CACHE=<eadro-cache>` with a fresh Teacher cache. The Teacher rebuilds its own features on exactly those windows and records the source manifest digest. Validation reports overlap inherited from the source protocol. The default Eadro chronological split retains its isolation checks.

### D0 and eight other models on TT, SN and RE2-OB

Run from the repository root with the data paths in `configs/{tt,sn,re2ob}.json`.

```bash
.venv/bin/python -m scripts.compare_cases all --device cuda
```

This trains nine models on five TT folds, five SN folds and one RE2-OB case split. The D0 Teacher uses local and graph features together for localization with Edge GRU disabled. Two Students share that Teacher for LCR distillation, with topology weighting enabled only for the second. Use `--resume` on a completed eight-model run to train just the additional Student per fold. See [case comparison and recovery](docs/FAULT_EVENT.md#nine-model-case-comparison-with-d0) for details.

### D0 Teacher improvements on the same cases

```bash
.venv/bin/python -m scripts.compare_teacher all --device cuda
```

The [eight-way Teacher comparison](docs/FAULT_EVENT.md#d0-teacher-improvements) tests KPI clipping, a node-wise MLP and a statistical shortcut individually and in every combination. Use `--source artifacts/all-cases.RUN_ID` to reuse a previous nine-model run's input caches. Each fold trains fresh weights for all eight variants.

### Original graph-only localization comparison on TT and SN

Use the [fault-event protocols](docs/FAULT_EVENT.md) to compare all eight models on held-out injections. A single collection run can contribute separate injections to different splits. The 7:1:2 option keeps at least two training injections per service and tests each injection once across five folds. The original three-fold option uses one injection per service in each split.

```bash
DEVICE=cuda EVENT_RATIO=7:1:2 FOLDS="1 2 3 4 5" bash scripts/compare_fault_event.sh sn
DEVICE=cuda EVENT_RATIO=7:1:2 FOLDS="1 2 3 4 5" bash scripts/compare_fault_event.sh tt

# Original 1:1:1 allocation
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh sn
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh tt
```

Omit `FOLDS` to run only fold 1. Each invocation writes a new directory under `artifacts/` with per-fold results in `comparison.csv`, fold averages in `summary.csv` and event averages by fault type in `fault_summary.csv`.

### Local and graph features for localization

Run the [five-way localization ablation](docs/FAULT_EVENT.md#local-and-graph-features-for-localization) on the TT/SN 7:1:2 folds or the [fixed RE2-OB case split](docs/RE2OB.md#local-and-graph-features-for-localization). By default each command discovers a matching experiment, re-evaluates its supervised Student and Teacher checkpoints and trains three alternative Teacher ranking heads end to end.

```bash
.venv/bin/python -m scripts.compare_local_graph sn --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --device cuda
.venv/bin/python -m scripts.compare_local_graph re2ob --device cuda
```

### Teacher fusion comparison

The [second-stage experiment](docs/FAULT_EVENT.md#teacher-fusion-comparison) re-evaluates D and E from the matching A–E run and trains three gated concatenation variants on the same windows. The last command compares all five designs using validation scores, with equal weight for each application.

```bash
.venv/bin/python -m scripts.compare_local_graph sn --stage fusion --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --stage fusion --device cuda
.venv/bin/python -m scripts.compare_local_graph re2ob --stage fusion --device cuda
.venv/bin/python -m scripts.fusion_report
```

### D-concat with Edge GRU

Run the [paired edge experiment](docs/teacher-encoders.md#d-concat-with-edge-gru) on five TT/SN event folds and the fixed RE2-OB case split. Each fold uses one newly built cache with per-second call features. The default comparison trains D0 (window summaries) and D2 (summaries plus a 16-dimensional Edge GRU).

```bash
.venv/bin/python -m scripts.compare_local_graph re2ob --stage edge --device cuda
.venv/bin/python -m scripts.compare_local_graph sn --stage edge --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --stage edge --device cuda
.venv/bin/python -m scripts.fusion_report --stage edge
```

Add `--edge-sweep` to each command to include the 8- and 32-dimensional models. To extend a completed pair, add both `--edge-sweep` and `--resume artifacts/<app>-concat-edge.<id>` to the original training command.

### Within-run temporal comparison

```bash
DEVICE=cuda bash scripts/compare_run_temporal.sh tt
DEVICE=cuda bash scripts/compare_run_temporal.sh sn
```

The runner trains, selects checkpoints on validation and evaluates five models for each app. It runs the GRU + GATv2 Teacher, Eadro, MODIFy, the supervised Student and the Student with LCR distillation (localization logits, window context and unordered call relations) from the new Teacher checkpoint. It checks the shared window digest and test denominators across all five reports before writing `comparison.csv`. Each app prints its own `artifacts/<app>-run-temporal.*/` output path.

The `run-temporal` split follows MODIFy's within-run time split and keeps the project's 10-second windows with one-second strides. For each collection run, the first 70% of the timeline is development and the final 30% is test. The last 10% of development is reserved for validation, yielding approximately 63/7/30 by time. The repository's window and label rules apply independently inside each partition. Raw telemetry intervals cannot overlap across partitions. An injection spanning a cutoff can contribute separate windows to multiple partitions, and the split audit records shared fault events.

The script uses the existing TT/SN paths, 20 epochs, batch size 16, and the same validation F1 floor of 0.995 for all five models. Its Teacher/Student defaults use log levels, per-service KPI z-scores and context localization, with static topology for TT. Override `DATA_ROOT`, `EPOCHS`, `BATCH_SIZE`, `MIN_VALIDATION_F1`, `LOG_FEATURES`, `KPI_NORMALIZATION` or `STATIC_TOPOLOGY` to match a previous experiment. For a CPU smoke run, set `DEVICE=cpu EPOCHS=1 LIMIT_PER_GROUP=16`. A completed run-temporal 70/30 Eadro cache can be reused through `EADRO_CACHE_DIR`. Normalization and log vocabularies are fitted on the new training windows. If training stops during MODIFy after Teacher and Eadro finish, set `RESUME_DIR` to the interrupted comparison directory and rerun with the same device, epochs, batch size and validation F1 floor. This preserves the failed MODIFy artifacts, trains a fresh MODIFy checkpoint, and then runs both Students. Set `MODIFY_LR` to override its learning rate for the retry.

### KPI normalization comparison

`--kpi-normalization global-log1p` uses the default KPI representation. It applies signed `log1p` and scales each KPI using statistics shared by services. `--kpi-normalization service-zscore` applies a direct z-score for each service and KPI, using the local Eadro baseline’s scale of 1 when the training standard deviation is at most `1e-6`. The public preprocessing uses `std + 1e-8`. This mode fits each service's statistics from raw metric records in the union of its training windows, counting overlapping timestamps once per raw record. Eadro's public preprocessing fits on the complete input CSV. Here, validation and test membership never participates in fitting. Under the window-random protocol, telemetry that occurs in both train and test is still shared by those windows. If a service KPI had no valid training observation, its normalized value is zero.

Log and trace feature transforms, masks and graph construction use the existing pipeline. Regenerate the cache and retrain for each mode. Results include `kpi_normalization` and the cached window identity. The wrapper accepts the same option as `KPI_NORMALIZATION`. To compare the two on exactly the Eadro window manifest, run:

```bash
export EADRO_WINDOW_CACHE=artifacts/eadro/tt-upstream-random/cache
for mode in global-log1p service-zscore; do
  DEVICE=cuda PROTOCOL=eadro LOG_FEATURES=levels KPI_NORMALIZATION="$mode" \
    STATIC_TOPOLOGY=1 CONTEXT_LOCALIZATION=1 EPOCHS=20 BATCH_SIZE=16 \
    bash scripts/train_tt.sh
done
```

### Drain and Hawkes log features

The fixed-depth Drain parser masks common variables and groups messages by token length, prefix and similarity. Fit the vocabulary on the union of retained training intervals. A raw log event in multiple sliding windows counts once in the fit. Keep up to `log_max_templates` frequent templates (default 16) plus a channel for unknown and low-frequency templates. Matching uses the frozen parser for validation and test. Cache metadata contains hashed template tokens and the fitted parameters.

The multivariate exponential Hawkes model estimates a baseline and nonnegative cross-template excitation on the same training intervals, using a regularized point-process likelihood. `log_hawkes_decay` defaults to 3 per second. Each service starts a fresh history at the window boundary. At each slice end the model emits the baseline plus the exponentially decayed contributions of its own log events within the observed prefix. The intensity features are masked until the service has a log in the current window. Service sequences, original log-level counts and the Teacher's early fusion all use the existing path.

Eadro's published preprocessing fits Tick's HawkesADM4 per service-window and exports its fitted **baseline** vector. This implementation fits one shared Hawkes model using training data and exports the **conditional** intensity at each slice end. Both encode template-specific temporal activity. The per-slice calculation keeps the window causal and avoids fitting a solver for every sliding window. [Drain paper](https://doi.org/10.1109/ICWS.2017.13) · [Eadro log implementation](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/single_process.py#L1-L48)

For TT, set `STATIC_TOPOLOGY=1` to add dependencies from [Eadro's TT topology](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/util.py) for directed calls missing in each window. The runtime transform preserves observed call features, marks supplemental edges with a static indicator, and works with existing caches. Set `MIN_VALIDATION_F1` to select the highest gated MRR among epochs meeting that validation F1 floor. If none qualifies, the script reports the fallback to the highest validation F1. Set `BATCH_SIZE` to override the configured batch size for throughput experiments.

Set `CONTEXT_LOCALIZATION=1` to give the shared per-service localization head both the service embedding and the mean/max pooled embeddings of its own graph. This flag can be combined with `STATIC_TOPOLOGY=1` and reused with existing caches. Evaluation restores the head architecture from the checkpoint.

## Student and knowledge distillation

The default distilled Student uses [LCR](configs/student_lcr.json). Run `bash scripts/train_student.sh` with `CACHE_DIR` and `TEACHER_CHECKPOINT` set. Explicit `context` (LC) and `supervised` modes remain available. See [fault-influence-aware weighting](docs/INFLUENCE.md) for the optional `INFLUENCE=fault` switch and matched comparisons.

The graph-free Student supports supervised training and five independently weighted losses for node representations, unordered relations, localization logits, window context and directed one- and two-hop relations. It reuses the Teacher's node features, normalization, labels, and cached splits. Its inference API needs only node sequences, window membership, service IDs for ranking, and optional masks; no Teacher or call graph is required.

See [Student usage and architecture](docs/STUDENT.md) for node export, training, evaluation, inference, frozen-Teacher checks and matched latency comparisons. The [Student ablation runner](docs/STUDENT.md#matched-student-experiments) compares five core variants, a 15-run screen or all 32 loss combinations on validation. Existing Teacher commands and model behavior remain unchanged.

## Teacher encoder comparisons

The same training and evaluation commands support GRU, MambaSL and a temporal Transformer, plus GATv2, GDT-style attention, Dune and edge-aware DSNN. See [Teacher encoder comparisons](docs/teacher-encoders.md) for the six experiment commands, source references, model options and timing definitions.

Run `DEVICE=cuda bash scripts/compare_edge_gru.sh sn` to compare the baseline GRU + GATv2 Teacher with an optional GRU for directed call edges. Use `tt` or `re2ob` for the other datasets. Both runs share one new window cache. See the [Edge GRU experiment](docs/teacher-encoders.md#edge-gru-experiment) for split settings, cache reuse, and coverage checks.

Pass the resulting run directory to `DEVICE=cuda bash scripts/compare_temporal_kd.sh <run-directory>` to compare LCPR-topology with [within-window state and change distillation](docs/STUDENT.md#within-window-temporal-distillation). Both variants share frozen Teacher targets and keep Student inference graph-free.

## Eadro baseline

See the [independent Eadro reproduction](eadro/README.md) for preprocessing, training and evaluation commands. The baseline can match an existing Teacher window manifest while rebuilding Eadro's own modality inputs and fixed service graph.

## MODIFy baseline

See the [MODIFy reproduction](modify/README.md) for the TT and SN commands. It reuses the Eadro modality cache and the common validation/test evaluation protocol, with trace diffusion, separate Transformer encoders, adaptive convolutional fusion, and graph attention.

## ART baseline

See the [ART reproduction](art/README.md) for the TT and SN commands. It defaults to the original `upstream-random` comparison protocol and provides normal-only forecasting, deviation-based detection, service ranking and failure triage.

## TVDiag baseline

See the [TVDiag TT/SN adaptation](tvdiag/README.md) for Jaeger instance graphs, supervised FastText alert embeddings, and fault type classification on known incidents. It supports event-level runs, matched Teacher window manifests, and a shared-feature control.

## RCAEval RE2-OB comparison

Run the eight-model comparison on three rotations of the 90 RE2-OB cases.

```bash
.venv/bin/python -u -m scripts.compare_cases re2ob --three-fold --device cuda
```

See [the Online Boutique adapter and server commands](docs/RE2OB.md) for
the split design, results, resuming and earlier single-split experiments.

## STAR baseline

See the [STAR adaptation](star/README.md) for anomaly detection, fault triage
and service ranking on the same TT, SN and RE2-OB windows as the Teacher.

## OrEdge baseline

See the [OrEdge adaptation](oredge/README.md) for detection-only comparisons on
TT, SN and RE2-OB using shared window manifests and validation-selected thresholds.
