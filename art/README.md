# ART baseline

This adaptation implements anomaly detection, failure triage, and service root cause ranking from [Sun et al., ASE 2024](https://nkcs.iops.ai/wp-content/uploads/2024/09/ART24_to_ASE.pdf), using the [public artifact](https://github.com/bbyldebb/ART) as a reference. The paper evaluates two different datasets with instance-level telemetry. The commands here run against TrainTicket and SocialNetwork with this repository's service-level evaluation protocol.

## Run on TrainTicket and SocialNetwork

```bash
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/run_art.sh tt
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/run_art.sh sn
```

By default the runner rebuilds the original `upstream-random` 10-second, one-second-stride window split from raw data using the existing app configuration. It logs the digest of the matched windows in `evaluation.json`. Window overlap and shared fault events are recorded in `split_audit`. Compare the digest to the previous models' `source_windows` before putting their results in the same table.

To reuse the features and exact windows from an upstream-random or run-temporal Teacher run, pass its cache directory:

```bash
CACHE_DIR=/path/to/teacher/cache DEVICE=cuda bash scripts/run_art.sh tt
```

Set `EADRO_WINDOW_CACHE` to build Teacher features on an existing Eadro window manifest when there is no matching Teacher cache. Set `DATA_ROOT` when the raw files are at a different path. The runner defaults to the previous comparison's log levels and per-service KPI z-scores. New caches honor `LOG_FEATURES` and `KPI_NORMALIZATION`. Set `DEVICE=cpu EPOCHS=1 LIMIT_PER_GROUP=16` for a smoke run with a fresh cache.

The runner uses `THRESHOLD_POLICY=validation-f1` for the common comparison table. To use ART's threshold estimated exclusively from normal validation windows, set `THRESHOLD_POLICY=evt`. Both sets of metrics are saved in each evaluation report, with EVT in `fixed_evt`.

## Method and evaluation

- **Forecast.** The last slice of each matched window is the prediction target. The model first applies Transformer attention across telemetry channels, with service values forming each channel token, then a shared GRU per service, followed by two GraphSAGE layers and a linear forecast. It uses a directed dependency graph from calls completed during the history prefix, with callee-to-caller messages and no target-slice edges. Empty graphs retain the GraphSAGE root transform. Forecast fitting uses only known-normal training windows and masked MSE. Normal validation MSE chooses the checkpoint.
- **Detection and localization.** Squared forecast errors produce per-service deviations (ILD). ART forms the system deviation (SLD) from the three largest service deviations, weighted by their L1 norms as described in the paper. The artifact's default branch sums the selected vectors directly. SLD's L1 norm is the anomaly score, and cosine similarity to SLD ranks services. The EVT option fits a generalized Pareto tail with an empirical fallback. Scoring uses the repository's window-level Detection F1/AP, service Top-K/MRR, gated equivalents and event recall. The paper uses alert grouping and known incident onsets in its separate localization experiment.
- **Triage.** An event's mean SLD across training windows initializes the cut tree. It selects channels by variance, chooses cut points by cosine separation, and merges sibling clusters by within-cluster cosine distance. Training fault-type labels map clusters to types. In test, type prediction uses the current window's SLD. The report includes weighted F1 for known fault windows and alert-gated type accuracy. Predictions expose the cut channels when alerting.

The adaptation uses the existing normalized Teacher channels and their observation masks, 10-second service windows, a history-only call graph and PyG. The paper uses minute-resolution instance snapshots and deployment edges. The public code uses DGL GraphConv in its graph encoder and draws test-time localization windows around supplied failure cases. These results measure ART under the matched TT/SN protocol.

Individual stages are available through `python -m art.cli prepare`, `train`, and `evaluate`. Checkpoints bind to the exact feature and prefix-graph metadata. `results/predictions.json` contains anomaly scores, alert decisions, rankings and triage outputs. `forward_seconds` times the forecasting model across the test set, with CUDA synchronization when applicable.
