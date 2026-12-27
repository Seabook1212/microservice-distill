# RCAEval RE2-OB comparison

RE2-OB provides service metrics, logs, traces, a fault injection timestamp and a
root service for each Online Boutique case. This repository uses the cases for
supervised window detection and service ranking. The RCAEval benchmark itself
supplies the incident and evaluates root cause identification, so its published
RCA scores use a different protocol. [RCAEval dataset card](https://huggingface.co/datasets/phamquiluan/RCAEval) · [Benchmark paper](https://doi.org/10.1145/3701716.3715290)

## Three-fold comparison of eight models

From the repository root, use the data path in `configs/re2ob.json` or supply
`--data-root` pointing to the directory of RE2-OB case folders.

```bash
.venv/bin/python -u -m scripts.compare_cases re2ob --three-fold \
  --device cuda --epochs 20 --batch-size 16
```

For a short smoke test on six real cases, run a separate comparison.

```bash
.venv/bin/python -u -m scripts.compare_cases re2ob --three-fold \
  --device cpu --epochs 2 --re2ob-smoke-groups 2 --limit-per-group 8
```

Each of the 30 service/fault pairs has three repetitions. A, B and C denote
their order after the original seed-42 shuffle within each pair. Fold 1
reproduces the previous case assignment. Every fold trains fresh models,
fits preprocessing on that fold's training set and selects checkpoints
and thresholds using its validation set.

| Fold | Train | Validation | Test |
| --- | --- | --- | --- |
| 1 | A | B | C |
| 2 | B | C | A |
| 3 | C | A | B |

Each case contributes all its pre- and post-injection windows to one role per
fold. Every case is tested once. The experiment measures performance on new
repetitions of known service/fault pairs. It does not measure generalization
to unseen pairs or variability across training seeds.

The five baselines are Eadro, MODIFy, ART, STAR and OrEdge (detection only).
The GRU + GATv2 Teacher uses concatenation, input clipping at ±20, a node MLP
and the statistical shortcut. Both Students use clipping and the context
localization head. Only the LCR Student uses the frozen same-fold Teacher
for logit, context and relation distillation. Topology weighting stays off.

The runner prints the directory `artifacts/re2ob-three-fold.<id>`. To resume,
repeat the original command with `--resume artifacts/re2ob-three-fold.<id>`,
substituting the printed path. It skips completed phases. A fresh run can
reuse compatible inputs from all three folds with `--source
artifacts/re2ob-three-fold.<id>/re2ob`.

- `comparison.csv` contains 24 model/fold rows, including the model variant.
- `summary.csv` reports three-fold means and sample standard deviations.
- `student_deltas.csv` compares LCR against supervised training within each fold.
  Rates use percentage points and MRR uses absolute differences.
- `re2ob/case_rotation.csv` records the role of every case in all three folds.
- `re2ob/fault_summary.csv` weights each test injection equally within a fault type.

The earlier nine-model command without `--three-fold` retains its single RE2-OB
split and its original Teacher and Student configurations.

## Run all six models

From the repository root, point to the directory containing
`re2ob_<service>_<fault>_<rep>/` folders with `metrics.json`, `logs.csv`,
`traces.csv` and `inject_time.txt`. The directory can contain other RCAEval
subsets. The server can use its existing Python environment.

```bash
DATA_ROOT="/data/fan/experiment/data" DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 \
  bash scripts/compare_re2ob.sh
```

Use `PYTHON_BIN=/path/to/python` for an alternate Python environment.
The command writes to a fresh `artifacts/re2ob-comparison.*/` directory. It
builds a Teacher cache, fits a separate Eadro modality cache on the same
manifest, prepares ART forecast graphs, and trains and evaluates Teacher,
supervised Student, distilled Student (LCR, using logits, context and unordered call relations), Eadro, MODIFy, and
ART. Use `CACHE_DIR` and `EADRO_CACHE_DIR` to reuse compatible caches. Pass
`DATA_ROOT` again if the raw export is outside the configured path, since ART
reads the trace CSVs for its forecast graphs.

`comparison.csv` checks the six reports for identical test window identity,
test denominators, batch size and device. It includes validation-selected
thresholds, detection F1, average precision, event recall, ungated and gated
localization, parameter counts and timings. Forward time sums the model
forwards over test batches. It excludes raw telemetry conversion and is
distinct from single-window online latency. The supervised models use the
existing checkpoint selection rule with `MIN_VALIDATION_F1=0.995` and its
fallback to validation F1. ART selects its forecaster by normal validation
error and calibrates the alert threshold by validation F1 in this comparison.

For a short CPU run on six real cases, use:

```bash
DATA_ROOT="/path/to/data" DEVICE=cpu EPOCHS=1 LIMIT_PER_GROUP=8 \
  RE2OB_SMOKE_GROUPS=2 bash scripts/compare_re2ob.sh
```

`RE2OB_SMOKE_GROUPS` limits the number of service/fault pairs to parse.
`LIMIT_PER_GROUP` limits the number of pre- and post-injection windows per case
separately. Both default to zero, which uses the entire selected export.

### Run Teacher on its own

```bash
.venv/bin/python -m teacher.cli preprocess --config configs/re2ob.json \
  --data-root "/path/to/data" --cache artifacts/re2ob-cache
.venv/bin/python -m teacher.validate artifacts/re2ob-cache
.venv/bin/python -m teacher.cli train --config configs/re2ob.json \
  --cache artifacts/re2ob-cache --output artifacts/re2ob-teacher \
  --epochs 20 --batch-size 16 --device cuda --min-validation-f1 0.995
.venv/bin/python -m teacher.cli evaluate --cache artifacts/re2ob-cache \
  --checkpoint artifacts/re2ob-teacher/best.pt --output artifacts/re2ob-test --device cuda
```

## Local and graph features for localization

Run the [A–E ablation](FAULT_EVENT.md#local-and-graph-features-for-localization) on the same held-out repetitions as the six-model experiment.

```bash
.venv/bin/python -m scripts.compare_local_graph re2ob --device cuda
```

The default command looks for a single matching `artifacts/re2ob-comparison.*` directory with `teacher-cache/`, `teacher/` and `students/supervised/`. Pass `--source artifacts/re2ob-comparison.<id>` to disambiguate. The runner re-evaluates A (supervised Student) and B (original Teacher) and trains C (local), D (concatenated) and E (gated) with the same validation rule. Use `--retrain-ab` to train all five on the previous cache. Use `--source fresh` to rebuild from `configs/re2ob.json` with an optional `--data-root`. For a short smoke test add `--re2ob-smoke-groups 2 --limit-per-group 8 --epochs 1` to the fresh command.

Each service and fault-type pair has three recorded cases. The test repetition differs from the training and validation repetitions. This tests repeat incidents of known combinations, while TT/SN hold out entire service and fault-type combinations. Keep the results separate.

The runner checks the cached pre- and post-injection intervals, service order, case assignments and window labels. It stores this single split under `fold-1/` in `artifacts/re2ob-local-graph.<id>/`. The fold standard deviations in `summary.csv` are empty. Use `comparison.csv` for the five models and `fault_summary.csv` for event averages over CPU, memory, disk, socket, delay and loss cases. The full split has five test cases per fault type. To resume an interrupted training run, repeat the command with `--resume artifacts/re2ob-local-graph.<id>`.

The [second-stage fusion comparison](FAULT_EVENT.md#teacher-fusion-comparison) uses this same split. Run `.venv/bin/python -m scripts.compare_local_graph re2ob --stage fusion --device cuda` to re-evaluate D and E and train F1, F2 and F3.

## Labels and splits

- Split the three complete repetitions of each service/fault pair across
  train, validation and test using seed 42, then generate windows. Both sides
  of an injection stay together. The adapter rejects overlapping selected
  telemetry ranges across cases.
- The default is a 10-second window, one-second slices and a one-second
  stride. Select 180 seconds on either side of the injection timestamp.
  Negative windows finish strictly before the timestamp. Positive windows
  start at or after the timestamp and end within the selected post-injection
  interval. A window uses samples in `(start, end]`.
- RCAEval labels the pre-injection part as normal and the post-injection part
  as faulty. The local files supply the injection onset. Recovery time and
  customer impact are unavailable, so the positive label means
  **post-injection under this protocol**. The 180-second horizon is a
  comparison setting in `configs/re2ob.json`, clipped to the exported
  case bounds. Change it or the window stride using a separate configuration
  and fresh caches.
- The inspected export contains 90 cases, six fault types and five annotated
  root services. With the default configuration, each split has 30 cases,
  5,100 negative windows and 5,130 positive windows, all with service-level
  roots. Window-level metrics use these windows as denominators. Event recall
  uses the 30 distinct injections per split. Case isolation does not infer
  separate deployments from repeated fault recordings.

## Features and graph evidence

| File | Mapping |
| --- | --- |
| `metrics.json` | Wide service/KPI series with Unix seconds. The eight channels are CPU, memory, disk I/O, socket, workload, errors, p50 latency and p90 latency. Use exported values and fit training-window statistics without forward filling. The timestamps are predominantly one second apart. Successive KPI values can repeat because export cadence and source update cadence differ. |
| `logs.csv` | `timestamp` is Unix seconds and `container_name` maps to the logical service. Use volume and explicit message levels for Teacher and Students. Untagged messages contribute to volume while their levels remain unknown. Eadro/MODIFy fit their Drain vocabulary and use Hawkes features. Explicit fault-injector messages are filtered. |
| `traces.csv` | Join by `(traceID, parentSpanID)` within the case. Map `frontendservice` to `frontend`. One call is one unique cross-service child span. Use microsecond `startTime` and `duration`; make the call available when both endpoints have completed. Keep missing parents and blank statuses as unobserved. Use nonzero gRPC codes and HTTP 5xx as errors and explicit gRPC deadline exceeded or HTTP 408/504 as timeouts. No ingestion timestamp is available, so this evaluation uses completion times. |
| `inject_time.txt` and case directory | Construct labels from the onset, service and fault type. Exclude case identity and all injection fields from model features. |

The stable catalog contains 11 application services, including Redis.
Infrastructure-only series such as passthrough clusters are excluded.
Teacher uses the observed per-window graph. Students use its node features
with no graph at inference. Eadro and MODIFy share a fixed graph derived from
pre-injection **training** calls plus self-loops. This preserves their
fixed-topology model interface on Online Boutique. ART uses calls available
through the end of its history prefix and optimizes forecasts on negative
training windows, with the shared Teacher normalization. All feature fitting
is confined to training windows. Readers process one case at a time.
