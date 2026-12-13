# OrEdge baseline

OrEdge detects anomalies in TT, SN and RE2-OB. It reports a score and an alert per window. Reports contain precision, recall, F1, average precision (PR-AUC/AP), event recall, parameter counts and runtime. An event counts as detected when any of its positive windows alerts.

## Run on the server

From the repository root, use the existing Python environment and the paths in the dataset configs.

```bash
DEVICE=cuda bash scripts/run_oredge.sh tt
DEVICE=cuda bash scripts/run_oredge.sh sn
DEVICE=cuda bash scripts/run_oredge.sh re2ob
```

TT and SN default to the project's existing `upstream-random` Eadro protocol with 10-second windows, 1-second slices and a 1-second stride. It can assign overlapping windows from the same event to different splits. RE2-OB uses the existing case-stratified split. For comparisons against a completed Teacher run, set `TEACHER_CACHE` to that run's window cache. The adapter checks the service catalog and reproduces the exact window manifest and labels.

```bash
TEACHER_CACHE=/path/to/teacher-cache DEVICE=cuda bash scripts/run_oredge.sh tt
CACHE_DIR=/path/to/existing-eadro-cache DEVICE=cuda bash scripts/run_oredge.sh sn
```

An existing Eadro-format cache fixes the window split and feature vocabulary. It works directly for TT and SN. The default RE2-OB run uses both latency and call count, so build its cache with OrEdge preprocessing. Set `TRACE_MODE=latency-zero` to use a legacy RE2-OB cache as a one-signal control. Set `TRACE_MODE=latency-count` to enable the call count on TT or SN when using an OrEdge-generated cache.

The runner writes a unique output directory under `artifacts/`. It defaults to 20 epochs, batch size 16, seed 42 and the settings in [configs/oredge.json](../configs/oredge.json). Use `DATA_ROOT`, `DEVICE`, `EPOCHS`, `BATCH_SIZE`, `SEED` and `OREDGE_CONFIG` to override them. The first epoch warms up the reconstruction block. A short run needs at least two epochs so that the classifier is also trained.

To run the steps separately, use the following commands and substitute the dataset config for each application.

```bash
.venv/bin/python -m oredge.cli preprocess --config configs/re2ob.json --cache artifacts/oredge-ob-cache
.venv/bin/python -m oredge.cli train --cache artifacts/oredge-ob-cache --output artifacts/oredge-ob-model --device cuda
.venv/bin/python -m oredge.cli evaluate --cache artifacts/oredge-ob-cache \
  --checkpoint artifacts/oredge-ob-model/best.pt --output artifacts/oredge-ob-results --device cuda
```

The validation split selects both the checkpoint and its maximum-F1 threshold. Test evaluation reuses that threshold. `evaluation.json` summarizes the run and `predictions.json` contains window IDs, anomaly probabilities, alerts and evaluation labels. `forward_seconds` sums synchronized batched forward passes and excludes loading and host-to-device transfers. `test_seconds` includes checkpoint and cache loading and score computation, through metric calculation before writing output. The parameter report counts the complete model, reconstruction path and shared orthogonal core separately.

## Source and dataset choices

The implementation follows the authors' released `FITS_Legendre` configuration. It uses separate modality projections and a shared RevIN, Legendre, NormLin and low-pass reconstruction core. Metrics and logs interact through ELU-kernel linear attention. Trace sequences are reconstructed separately. The time-domain and Legendre-domain squared residuals feed a shared service anomaly classifier. Max pooling the service anomaly probabilities gives each window score. The forward path uses service-level sequences without an adjacency matrix.

The paper and released code differ in parts of preprocessing and loss. This adaptation follows the public TT/SN tensor layout and squared Legendre residual in the code. The Legendre transform operates along time independently for every service and channel. The auxiliary training head follows the released partial-label setup and uses mapped fault services as anomalous during training. An anomalous window without a mapped service contributes unlabeled reconstruction only. The comparison uses AdamW from the existing environment, keeps the reconstruction warmup and decay schedule, and leaves test data outside checkpoint and threshold selection.

The data loader uses the existing Eadro modality cache format. KPI and trace normalization use training intervals, with a training-fitted Drain vocabulary and one Hawkes baseline per service and window. The log vector is broadcast along time as in the authors' TT/SN loader. Template limits include 59 for TT, 6 for SN and 32 for RE2-OB, with one additional unknown-template channel. Actual width depends on the fitted vocabulary. The default solver is the project's SciPy backend. Tick is optional via `HAWKES_BACKEND=tick`.

The published Eadro preprocessor writes mean inbound latency to channel 0 of a two-channel trace array, leaving channel 1 zero. The TT and SN defaults follow that convention at the model input. RE2-OB uses 8 existing KPI channels and a locally adapted pair of per-second trace features, mean inbound latency and completed inbound call count. The per-run cache stores the optional two-channel features separately so that its existing one-channel Eadro reader stays compatible.

[OrEdge preprint](https://arxiv.org/abs/2608.00309) · [Author implementation, reference commit](https://github.com/theamrzaki/MicroService_Twin_Original/tree/6c3cf0eb70cd1844cc3890c036cedd2fca9d74d6) · [Eadro trace preprocessing](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/single_process.py#L67-L103). The reference commit has no repository-level license file, so the model operators here are independently implemented.
