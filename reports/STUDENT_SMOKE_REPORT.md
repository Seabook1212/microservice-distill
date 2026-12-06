# Student and Distillation Smoke Report

Date: 2026-12-07 (Asia/Shanghai). Environment: Intel Mac CPU, Python 3.12, PyTorch 2.2.2, two PyTorch threads. The original Teacher implementation, training behavior, dataset configs, and remote data paths were not modified.

## Scope and completed stages

Both applications reused their existing real-data `artifacts/{tt,sn}-smoke` caches and historical `artifacts/{tt,sn}-smoke-model/best.pt` checkpoints. These are locally available smoke Teachers, not the separately trained server checkpoints. No new data split or feature definition was introduced. Each application exported a node-only cache, trained all four modes for one epoch, saved and reloaded checkpoints, evaluated on the identical test split, and ran standalone inference from a node-feature JSON without labels or graphs. Supervised training was executed without either `--cache` or `--teacher-checkpoint`.

TT uses 21/12/12 train/validation/test windows; SN uses 15/12/12. There are 6 valid localized TT test windows and 3 SN test windows, with two independent test injection events per application. SN validation has no mapped localization targets in this historical smoke sample. TT completed two optimizer updates per mode; SN completed one. All four modes start from the same Student initialization and shuffle seed. Teacher construction occurs before resetting the Student seed so loading a Teacher does not change the initialization across ablations.

All enabled losses were finite. Distillation training checked exact node inputs and ordering, checkpoint metadata, and matching source manifests. Teacher weights/buffers were hashed before and after training; all digests remained unchanged and all Teacher gradients remained absent. Combined training counted 567 representation nodes and 190 unique within-window relation pairs for TT, and 180 nodes and 229 pairs for SN. Counts accumulate across training windows, not globally unique service pairs. Full loss values, counts, validation results, and freeze audits are in `student-training.json`.

## Quality on the shared test split

Each model uses its own threshold selected on the same validation split using the existing maximum-F1 rule. No test tuning was performed. Metrics remain window-level; PR-AUC is average precision.

| App | Model | Precision | Recall | F1 | PR-AUC(AP) | Top-1 | Top-3 | Top-5 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TT | teacher | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TT | supervised | 1.0000 | 0.8333 | 0.9091 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TT | representation | 1.0000 | 0.8333 | 0.9091 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TT | relation | 1.0000 | 0.8333 | 0.9091 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TT | combined | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SN | teacher | 1.0000 | 0.6667 | 0.8000 | 1.0000 | 0.6667 | 0.6667 | 1.0000 | 0.7500 |
| SN | supervised | 0.0000 | 0.0000 | 0.0000 | 0.7500 | 0.6667 | 0.6667 | 0.6667 | 0.6970 |
| SN | representation | 0.0000 | 0.0000 | 0.0000 | 0.4722 | 0.6667 | 0.6667 | 0.6667 | 0.6944 |
| SN | relation | 0.0000 | 0.0000 | 0.0000 | 0.2130 | 0.6667 | 0.6667 | 0.6667 | 0.6970 |
| SN | combined | 0.0000 | 0.0000 | 0.0000 | 0.2130 | 0.6667 | 0.6667 | 0.6667 | 0.6970 |

Gated localization uses the same valid-anomaly denominator and additionally requires a detection alert. Missed detections contribute zero.

| App | Model | Gated Top-1 | Gated Top-3 | Gated Top-5 | Gated MRR |
|---|---|---:|---:|---:|---:|
| TT | teacher | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TT | supervised | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| TT | representation | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| TT | relation | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| TT | combined | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SN | teacher | 0.6667 | 0.6667 | 0.6667 | 0.6667 |
| SN | supervised | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SN | representation | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SN | relation | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SN | combined | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

These scores validate execution only. In particular, all SN Students have detection F1=0 after a single optimizer update: they miss the anomalous test windows at their validation-selected thresholds. The run does not establish useful detection accuracy or a distillation improvement. TT's high scores on this small, biased historical sample do not establish generalization either.

## Model forward latency

Measured sequentially after training had finished, on the same CPU and all 12 test windows per application. Batch size 1, 10 warm-up calls per model/window, then 30 timed repetitions: 360 measurements per model. Reported milliseconds are per batch. The implementation synchronizes CUDA before and after timing when CUDA is selected, but CUDA was not tested here. Student inputs are node-only; Teacher inputs include already-prepared graphs. Disk IO, device transfers, feature aggregation, graph construction, and output serialization are outside timing. There is no complete online raw-telemetry entry point, so no end-to-end latency is claimed.

| App | Model | Parameters | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| TT | teacher | 109698 | 1.8049 | 2.5867 |
| TT | supervised | 45954 | 1.0868 | 1.7487 |
| TT | representation | 45954 | 1.0885 | 1.6580 |
| TT | relation | 45954 | 1.0633 | 1.5444 |
| TT | combined | 45954 | 1.0556 | 1.6921 |
| SN | teacher | 109698 | 1.6066 | 2.4719 |
| SN | supervised | 45954 | 0.8476 | 1.4319 |
| SN | representation | 45954 | 0.8637 | 1.4073 |
| SN | relation | 45954 | 0.9257 | 1.4829 |
| SN | combined | 45954 | 0.8728 | 1.3560 |

Machine-readable quality, thresholds, event recall, measurement scope, and timing results are in `tt-student-comparison.json` and `sn-student-comparison.json`. All Student modes have the same architecture; timing differences between modes are measurement variability, not architectural speed differences.

## Commands executed

Node exports:

```bash
.venv/bin/python -m student.cli export-nodes --cache artifacts/tt-smoke --output artifacts/tt-student-nodes
.venv/bin/python -m student.cli export-nodes --cache artifacts/sn-smoke --output artifacts/sn-student-nodes
```

Final training/evaluation run (Bash; repeated for both applications and all four modes):

```bash
for app in tt sn; do
  for mode in supervised representation relation combined; do
    args=()
    if [[ "$mode" != supervised ]]; then
      args=(--cache artifacts/$app-smoke --teacher-checkpoint artifacts/$app-smoke-model/best.pt)
    fi
    .venv/bin/python -m student.cli train --config configs/student_$mode.json       --nodes artifacts/$app-student-nodes --output artifacts/$app-student-$mode       --epochs 1 --device cpu "${args[@]}"
    .venv/bin/python -m student.cli evaluate --nodes artifacts/$app-student-nodes       --checkpoint artifacts/$app-student-$mode/best.pt       --output artifacts/$app-student-$mode/results --device cpu
  done
done
```

For each application, a single-window JSON was written from the node-only test cache using the example in `docs/STUDENT.md`. The following commands then ran sequentially for `app=tt` and `app=sn`:

```bash
.venv/bin/python -m student.benchmark --cache artifacts/$app-smoke   --nodes artifacts/$app-student-nodes --teacher-checkpoint artifacts/$app-smoke-model/best.pt   --student supervised=artifacts/$app-student-supervised/best.pt   --student representation=artifacts/$app-student-representation/best.pt   --student relation=artifacts/$app-student-relation/best.pt   --student combined=artifacts/$app-student-combined/best.pt   --batch-size 1 --warmup 10 --repeats 30 --device cpu   --output reports/$app-student-comparison.json
.venv/bin/python -m student.cli infer --checkpoint artifacts/$app-student-combined/best.pt   --input artifacts/$app-student-input.json --output artifacts/$app-student-inference.json --device cpu
.venv/bin/python -m pytest -q
bash -n scripts/train_student.sh
git diff --check
```

Training/evaluation logs were redirected to `/tmp/<app>-student-<mode>.log`; benchmark logs to `/tmp/<app>-student-benchmark.log`. Permanent result JSON files are under `reports/` and `artifacts/` as described above.

## Tests and remaining experiments

All **19 tests passed**, including the nine existing Teacher tests. New coverage includes heterogeneous node counts, isolation between windows and services, invalid-node pooling masks, single-slice GRU equivalence, label masking and no-localization batches, no-edge batches in all four modes, pair deduplication and cross-window filtering, exact distillation formulas, frozen Teacher weights/gradients, node alignment failures, graph-free cache export with identical normalization, checkpoint reload, and service-name ranking. Only the existing PyTorch/Python AST deprecation warnings remain (`student-tests.txt`).

Not run: full-window multi-epoch experiments, repeated seeds, distillation weight tuning, CUDA measurements, or accuracy comparisons using the formal server-trained Teachers. Static-topology/contextual Teachers are restored by checkpoint configuration, but this real-data Student smoke used the original dynamic-graph/local-head Teachers. Future comparisons must retain the same cache, split protocol, hardware, batch size, and validation selection rule. The normal-run correlations and incomplete SN service mapping documented in the Teacher report remain applicable.

## Files and artifacts

New implementation: `student/model.py`, `student/data.py`, `student/distill.py`, `student/cli.py`, `student/benchmark.py`, and package initialization. New configuration: four `configs/student_*.json` files. New workflow: `scripts/train_student.sh`. Tests: `tests/test_student.py`. Documentation: README link and `docs/STUDENT.md`. Reports: this file, both comparison JSON files, `student-training.json`, and `student-tests.txt`.

Actual checkpoints and predictions are in `artifacts/<app>-student-<mode>/best.pt` and `artifacts/<app>-student-<mode>/results/`. Node caches and standalone inference input/output are also under `artifacts/` and excluded from Git. The original `teacher/` source and `configs/tt.json` / `configs/sn.json` were unchanged.
