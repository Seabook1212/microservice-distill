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
| Log timestamp | `2022-04-18 02:26:20.677` | `[2022-Apr-17 10:12:50.490796]` | Separate timestamp parsers; count log levels without feeding message text, account details, or experiment metadata to the model |
| Trace | `traceID/spanID/references/processID/processes` | Same fields; `span.kind` and status are often absent | Recover direct cross-service parent-child relationships using `CHILD_OF` |
| Metrics | `timestamp` plus seven columns | Same fields | Average finite values within each five-second slice and retain per-feature observation masks |

The metric columns are `cpu_usage_system`, `cpu_usage_total`, `cpu_usage_user`, `memory_usage`, `memory_working_set`, `rx_bytes`, and `tx_bytes`. Local values decrease over time and include repeated samples, so the exported columns are not treated as cumulative counters to be differenced again. The implementation averages their existing sampled values. The original units and upstream aggregation semantics of the CPU and network columns are not documented in the supplied data; these features are not presented as precisely defined utilization or byte-rate measurements. Logs have no template field. This version counts total logs and ERROR/WARN/INFO levels without fitting a message-template vocabulary.

**Time alignment:** the configuration preserves the numeric timestamps of metrics and fault records. Trace `startTime` and `duration` are converted from microseconds to seconds, and the resulting completion timestamps are shifted by -28800 seconds. Log strings are parsed as UTC numeric timestamps and then shifted by -28800 seconds. This is a relative alignment convention for these exports, not a claim that the recorded epoch values correctly represent UTC. Evidence from local files:

- In TT run `2022-04-18T102520...`, the fault record starts at `1650219920.520940` and metrics start at `1650219920`. The first log, `2022-04-18 02:26:20.677`, aligns to approximately 60 seconds after the run starts under this correction.
- In SN run `2022-04-17T181245...`, metrics start at `1650161565`. The log timestamp `2022-Apr-17 10:12:50...` aligns to approximately five seconds after the run starts.
- Directory timestamps are 16 hours ahead of the numeric reference axis when displayed as UTC. For each run, `audit.json` records metric ranges, sampling intervals, and corrected log/call ranges. Preprocessing fails if trace times do not overlap the run at all. The original collection timezone configuration still requires confirmation from the dataset authors.

The [official Eadro repository](https://github.com/BEbillionaireUSD/Eadro) links to the ICSE 2023 dataset and preprocessing code. No official train/validation/test manifest accompanied the local data. Upstream `align.py` randomly splits windows after generating them, which does not guarantee isolation of overlapping windows. This project therefore uses the run-based split below and does not describe it as an official split.

## Windows, labels, and leakage prevention

Defaults are a 60-second lookback window, five-second slices, and a 30-second stride. The local one-second metric records support this granularity. Intervals use `(start, end]`, and every feature must be available by the end of its slice. Only completed spans contribute statistics; spans ending after a window are excluded from its latency features. Both parent and child spans must be present to establish a call. Missing relationships are not inferred.

Fault runs are split chronologically by directory name using a 60/20/20 allocation, with at least one validation run. Each run and all its events belong to a single split. Normal runs are divided into non-overlapping 60/20/20 time segments, with every window fully contained in its segment. TT has only two independent normal runs, so three splits cannot each receive separate normal runs. Normal segments therefore retain within-run workload correlations, and results should not be interpreted as strict generalization across independent normal runs. The manifest preserves each window's run, timestamps, split, and event IDs.

By default, a positive window must lie entirely within one injection event (`positive_overlap=1`); the minimum overlap fraction is configurable. Boundary windows below the required overlap, windows touching multiple events, and fault gaps/recovery intervals are discarded rather than labeled normal. No user-impact labels are available: detection labels mean only that a system window occurs during fault injection. Positive windows with an unmapped single root cause still contribute to detection, with `target=-1`. Windows touching multiple events are discarded and counted because their labels are ambiguous.

Metric, log, and trace inputs exclude fault types, injected-instance names, and event IDs. Only counts are extracted from logs; messages with identifiable injection keywords are excluded and counted in the audit. Normalization is fitted only to observed values in cached training windows: apply signed `log1p`, then scale using training means and standard deviations. Missing values are set to zero, and masks are not scaled.

The service catalog comes from the full set of exported service identifiers, rather than root cause labels. Every catalog service remains a localization candidate, including nodes without call edges. Empty log/trace slices lack collector heartbeats, so they are treated as unknown rather than reliable zeros. Observed zero errors and missing error fields have different masks. Missing `error`/status fields do not imply a zero error rate. Without an explicit timeout marker, `timeout_observed=0`; high latency alone is not classified as a timeout.

## Model and output contract

- Node input `x=[N,12,34]`: 17 values (seven metric features, four log features, and three trace features for each of inbound and outbound calls), plus 17 per-feature masks. Service statistics and edge statistics are stored separately.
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

Set `PROTOCOL=eadro` to use 10 one-second slices per window and slide by one second. The retained windows are shuffled with the configured seed. The test set receives 30% of windows, and validation receives 10% of the remaining training pool (approximately 63/7/30 overall). For example, run `PROTOCOL=eadro bash scripts/train_tt.sh`, or pass `--protocol eadro` directly to `teacher.cli preprocess`. Graph features, causal timestamp boundaries and fault-label rules still follow this repository. This matches the public Eadro window size, stride and window-level split style. It produces a new seeded split, with a validation holdout, on this repository's labeled windows. Nearby windows and fault events can cross splits. Validation reports this overlap, so keep results separate from the default run-isolated benchmark. Supply `PROTOCOL=eadro` again when reusing this cache.

For TT, set `STATIC_TOPOLOGY=1` to add dependencies from [Eadro's TT topology](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/util.py) for directed calls missing in each window. The runtime transform preserves observed call features, marks supplemental edges with a static indicator, and works with existing caches. Set `MIN_VALIDATION_F1` to select the highest gated MRR among epochs meeting that validation F1 floor. If none qualifies, the script reports the fallback to the highest validation F1. Set `BATCH_SIZE` to override the configured batch size for throughput experiments.

Set `CONTEXT_LOCALIZATION=1` to give the shared per-service localization head both the service embedding and the mean/max pooled embeddings of its own graph. This flag can be combined with `STATIC_TOPOLOGY=1` and reused with existing caches. Evaluation restores the head architecture from the checkpoint.

## Student and knowledge distillation

A graph-free Student now supports supervised training, representation distillation, relation distillation, and both distillation losses together. It reuses the Teacher's node features, normalization, labels, and cached splits. Its inference API needs only node sequences, window membership, service IDs for ranking, and optional masks; no Teacher or call graph is required.

See [Student usage and architecture](docs/STUDENT.md) for node export, four mode configs, training/evaluation/inference commands, frozen-Teacher checks, and matched latency comparisons. Existing Teacher commands and model behavior remain unchanged.

## Teacher encoder comparisons

The same training and evaluation commands support GRU, MambaSL and a temporal Transformer, plus GATv2, GDT-style attention, Dune and edge-aware DSNN. See [Teacher encoder comparisons](docs/teacher-encoders.md) for the six experiment commands, source references, model options and timing definitions.
