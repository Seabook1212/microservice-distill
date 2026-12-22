# Fault-event evaluation on TrainTicket and SocialNetwork

The experiment asks whether a model can identify a known root service during a new fault injection of a different type. Each service has exactly one CPU load, one network delay and one network loss injection. This supports three disjoint partitions with all known roots represented. A conventional 70/10/20 allocation would leave some services out of validation or test.

## Split design

1. Group by the injection ID (run and record index). In each fault run, shuffle the three services and three fault types separately using seed 42. Assign each pair to train, validation or test by adding its two zero-based positions and the fold offset modulo three. Each partition has one example of every service and one of every fault type per run.
2. Rotate all roles over folds 1, 2 and 3. Each injection appears in test exactly once across the three runs of the experiment. For example, a service can have CPU in training, delay in validation and loss in test in fold 1. Fold 2 then tests delay and fold 3 tests CPU.
3. Divide each known normal run into three consecutive blocks and rotate them the same way. Use 10-second windows with one-second slices and stride. Keep windows wholly inside one injection or one normal block. Drop boundary windows, recovery periods and gaps between injections.
4. Refit normalization statistics and template vocabularies per fold using training observations. Rebuild the Teacher, modality and forecasting caches. Check service order, window identity, labels, event membership and cross-partition overlap before training. Check test predictions against the manifest before aggregation.

The exported TT and SN records give the following full-data counts. Window counts are ordered by fold.

| Dataset | Training windows | Validation windows | Test windows | Test injections per fold | Positive test windows per fold | Valid localization windows per fold |
| --- | --- | --- | --- | ---: | ---: | ---: |
| TT | 21,313 / 21,317 / 21,314 | 21,314 / 21,313 / 21,317 | 21,317 / 21,314 / 21,313 | 27 | 15,930 | 15,930 |
| SN | 2,729 / 2,735 / 2,730 | 2,730 / 2,729 / 2,735 | 2,735 / 2,730 / 2,729 | 12 | 1,320 | 1,210 |

SN has one unmapped `nginx-thrift` injection per partition. Its 110 windows count for detection only. Each TT partition contains nine examples of each fault type. SN contains four per type.

The same collection run may occur in different partitions. Results measure generalization to held-out service and fault-type combinations within the collection environment. They do not establish generalization to unseen services or future runs. Relative to the random-window protocol, the training fraction also drops from about 63% to one third. Accuracy differences can reflect both training size and the new split.

## Run the comparison

Run from the repository root with the project's existing baseline dependencies and dataset paths. For a quick pipeline check, use a small prefix of each injection and normal block.

```bash
DEVICE=cuda EPOCHS=2 LIMIT_PER_GROUP=6 bash scripts/compare_fault_event.sh sn
```

Run all three folds for the main comparison.

```bash
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh sn
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh tt
```

Defaults are fold 1, seed 42, 20 epochs and batch size 16. Set `DATA_ROOT` for a different raw dataset directory or `PYTHON_BIN` for a different Python executable. The script accepts `DEVICE`, `EPOCHS` (at least two), `BATCH_SIZE` and `MIN_VALIDATION_F1`. To reuse a completed preparation for one fold, set `PREPARED_DIR` to its `fold-N` directory containing `cache/`, `modalities/` and `graphs/`. Match `FOLDS=N` and `LIMIT_PER_GROUP` to that preparation. Use a clean invocation without a limit for reported experiments.

The canonical preprocessing options are `teacher.cli preprocess --protocol eadro --split-policy fault-event --event-fold N`. Eadro inherits the assignment via `--window-cache`. Each fold trains new weights and selects thresholds on validation F1. All test evaluations use the saved threshold and checkpoint.

| Models | Inputs and selection |
| --- | --- |
| Teacher | GRU and edge-aware GATv2, context localization, static prior on TT only, service-wise KPI z-scores and log level counts. Edge GRU is disabled. |
| Supervised and distilled Students | Identical node inputs and context head. LCR uses localization logits, window context and pairwise relations from the frozen Teacher of this fold. Influence weighting and temporal distillation are off. |
| Eadro and MODIFy | Shared modality cache with SciPy Hawkes and up to 32 templates plus an unknown bucket. |
| ART and STAR | Shared prefix graphs. Train on normal windows and select the lowest normal validation forecasting MSE. |
| OrEdge | Detection only. Uses the same modality cache and 32-template cap with `latency-zero` traces. Standalone runs may use different caps. Select by validation F1 after reconstruction warmup. |

Teacher, both Students, Eadro and MODIFy maximize gated MRR among checkpoints with validation F1 at least 0.995. If none qualify, they maximize validation F1. Keep this rule fixed across folds and avoid choosing hyperparameters or the best fold from test scores.

## Read the outputs

Each invocation creates `artifacts/<app>-fault-event.<id>/`. Keep TT and SN separate.

- `comparison.csv` records one row per model and fold. `summary.csv` gives unweighted means and sample standard deviations across the folds in this invocation. These describe variation across held-out events with a fixed seed. A three-fold run checks that every event was tested exactly once.
- `fold-N/events.csv` and `split.json` give event assignments, class counts, coverage and the source window digest. `fold-N/event_results.csv` records whether each injection triggered any alert and the fractions or mean scores over its windows.
- Compare detection F1 and average precision over all test windows. Report event recall separately. An event is detected if any of its positive windows triggers an alert. Raw localization metrics use all mapped positive windows. Gated Top-K and MRR use the same denominator and score missed alerts as zero. OrEdge has empty ranking fields.
- Compare distilled and supervised Students within the same fold before averaging their differences. Inspect results by service and fault type in the event file. Overlapping windows from one injection are correlated.
- Training and full evaluation times measure the corresponding CLI processes excluding preprocessing. Forward time sums model forwards over the entire test set at the configured batch size. Measure online latency separately.
