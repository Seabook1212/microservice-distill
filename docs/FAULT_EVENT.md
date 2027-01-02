# Fault-event evaluation

## Student-64 as a teaching assistant for Student-16

```bash
.venv/bin/python -u -m scripts.compare_student_assistant all \
  --source artifacts/all-student-capacity.RUN_ID --device cuda
```

Use a completed capacity comparison containing widths 16 and 64. The driver
uses the same case folds, seed 42, batch size and epoch budget as the source.
It reads each fold's selected Student-64 LCR checkpoint, verifies its A+B
origin and freezes it. A fresh Student-16 learns from labels and the
assistant's localization logits, pooled context and pairwise similarities.
The relation loss uses the same observed service pairs as direct LCR.
The assistant and the deployed Student both consume only node sequences.
The training-only 16 to 64 projection is excluded from the saved Student.

Use `--check-only` to audit the source without training. For a smoke test
pass `--smoke`, a smoke capacity run and its matching device. Use `tt`,
`sn` or `re2ob` in place of `all` for one dataset. To continue, repeat the
command with `--resume artifacts/all-student-assistant.RUN_ID`. Completed
phases are skipped and an interrupted phase restarts.

The report includes the original A+B Teacher, the Student-64 assistant,
the supervised and direct LCR Student-16 controls, and the new
`student-16-via-64-lcr` model. Only the last model is trained in this run.
Its time excludes the earlier Teacher and assistant training.
`paired_deltas.csv` and `delta_summary.csv` compare it separately with each
Student-16 control. Filter `baseline=student-16-lcr` to measure the effect
of switching to the assistant. Positive deltas indicate improvement, in
percentage points for rates and raw units for MRR.

## Student width comparison with the frozen A+B Teacher

Use the seed 42 ABF sweep. The driver reads the original case cache paths
from its settings and checks each fold's fixed `direction-AB` checkpoint.

```bash
.venv/bin/python -u -m scripts.compare_student_capacity all \
  --teacher-run artifacts/all-teacher-abf.RUN_ID \
  --reuse-supervised64 artifacts/all-student-clip.RUN_ID \
  --device cuda --epochs 20 --batch-size 16 --widths 32 16 8 64
```

The optional `--reuse-supervised64` reads compatible supervised controls
from the clipped TT/SN run and the three-fold RE2-OB case run. This leaves
91 new training runs across 13 folds. Omit it to train all 104 Students.
Use `tt`, `sn` or `re2ob` for one dataset. To run small widths only, omit
the reuse option and pass a subset such as `--widths 16 8`.

Add `--check-only` to validate inputs without GPU training. For a smoke
test use a reduced ABF run with its matching device, `--smoke --epochs 2`
and no reuse option. After interruption repeat the original command with
`--resume artifacts/all-student-capacity.RUN_ID`. Completed training and
test phases are reused. Interrupted phases restart from the beginning.

Each width sets both `hidden` and `output_dim` on the same Student.
The single-run equivalent is `student.cli train --width 16` with the usual
training options. All widths use KPI clipping at ±20 and context localization.
LCR matches localization logits, pooled context and service relations.
For smaller Students a training-only linear layer projects each service
to 64 dimensions before the context loss pools valid services. The ranking
and detection heads use the original width. The adapter is optimized with
the Student and omitted from the deployed checkpoint. Its size is recorded
in `model/training_audit.json`.

`comparison.csv` includes the Teacher and both Students at each width.
`summary.csv` gives per-dataset means and sample standard deviations over
folds. `paired_deltas.csv` and `delta_summary.csv` report LCR minus supervised
at matching widths, in percentage points for rates and raw units for MRR.
The latter also counts folds with a strictly positive change. Teacher and
reused control times are historical. New Student phase times include process
startup and data loading. Compare forward times separately.

## Paired training seeds for Direction and Direction + A+B

Keep the case assignments fixed at split seed 42. Train both variants for
each training seed on five TT folds, five SN folds and three RE2-OB folds.
A+B adds the local and statistics inputs to the detection head. Both
variants use the fixed checkpoint rule from the ABF study below.

```bash
.venv/bin/python -u -m scripts.compare_teacher_seeds all \
  --source artifacts/all-cases.RUN_ID \
  --re2ob-source artifacts/re2ob-three-fold.RUN_ID \
  --reuse-abf artifacts/all-teacher-abf.RUN_ID \
  --device cuda --seeds 42 123 2026 --epochs 20 --batch-size 16
```

The optional `--reuse-abf` reads both matching variants for one seed from
a completed ABF sweep. This saves 26 of 78 training runs. Omit it to train
all seeds. Add `--check-only` to audit inputs without training. For a quick
check, use `--smoke` with reduced caches and a matching smoke reference or
omit the reference. To continue a run, repeat the same command with
`--resume artifacts/all-teacher-seeds.RUN_ID`. Completed phases are reused.
An interrupted training phase restarts from epoch 1.

The output directory contains `comparison.csv` for individual runs and
`paired_folds.csv` for A+B minus Direction on each seed and fold.
`seed_summary.csv` averages folds equally within each dataset and seed.
The macro row averages datasets equally. `seed_deltas.csv` gives the
corresponding paired changes. In `stability.csv`, means and sample standard
deviations are across seeds. Scores use raw units. Changes in rates use
percentage points, while MRR and time changes use raw units and seconds.
Positive, tied and negative counts refer to the sign of the change.
When reusing the screening seed, inspect `scope=fresh` for the remaining
seeds and `scope=all` for the full comparison.

## Direction-Aware Teacher detection and graph correction

Run the six variants on the existing three-fold RE2-OB case caches.

```bash
.venv/bin/python -u -m scripts.compare_teacher_ablation re2ob --study abf \
  --source artifacts/re2ob-three-fold.RUN_ID --device cuda \
  --epochs 20 --batch-size 16 --seed 42 --lambda-local 0.3
```

For TT and SN use the corresponding application name and the case comparison
as `--source`. For all three use `all --source artifacts/all-cases.RUN_ID
--re2ob-source artifacts/re2ob-three-fold.RUN_ID`. A reduced cache requires
`--smoke` and uses only fold 1. To continue, repeat the same invocation and add
`--resume artifacts/re2ob-teacher-abf.RUN_ID`. Completed phases are reused.
An interrupted training phase restarts from epoch 1.

| Variant | A · Local detection | B · Stats detection | F · Graph correction |
|---|---|---|---|
| direction | Off | Off | Off |
| direction-A | On | Off | Off |
| direction-B | Off | On | Off |
| direction-AB | On | On | Off |
| direction-F | Off | Off | On |
| direction-ABF | On | On | On |

All variants retain the Direction-Aware GRU + GATv2 encoder, ±20 KPI clipping,
local MLP and masked KPI statistics. Only TT uses static topology. Each fold
trains a new baseline. The fixed validation F1 floor is 0.995, with the highest
validation F1 as fallback. Ranking loss, edge-conditioned messages and EMA are off.

- A and B append per-window mean and max pooling of the local MLP and KPI
  shortcut respectively to the graph detector. The additional columns start at zero.
- F first scores nodes using only the local MLP and its pooled context.
  The existing concat head computes a correction using local, directional graph
  and statistical features. The final score is `local + sigmoid(gate) * correction`
  with one gate per node and a zero-initialized correction output layer.
  The loss adds 0.3 times the local cross-entropy by default. Both heads use the
  same candidate mask and mapped fault windows. The single-model flags are
  `--local-detection`, `--stats-detection`, `--graph-correction` and `--lambda-local`.
  These switches default to off for existing models.

Use `validation.csv` to compare validation scores. The test results include
`summary.csv`, `comparison.csv` and per-dataset `fault_summary.csv`. For F models
`correction_fixes` and `correction_regressions` count raw Top-1 changes from
the local head to the final score on mapped positives, independent of alerts.
`paired_effects.csv` gives within-fold differences (on minus off) and
`contrast_means.csv` averages each comparison across folds. Rates are in
percentage points. MRR and time use absolute differences. The six runs omit
AF and BF, so these contrasts only cover observed pairs.

## Distilling the Direction-Aware Teacher

Run from the project root with a completed Teacher ablation and the previous
clipped Student comparison. The default Teacher for this study is the fixed
`direction` checkpoint with ranking loss and edge-conditioned messages disabled.

```bash
.venv/bin/python -u -m scripts.compare_direction_student all \
  --teacher-run artifacts/all-teacher-rank-edge.RUN_ID \
  --student-run artifacts/all-student-clip.RUN_ID \
  --device cuda --epochs 20 --batch-size 16
```

The runner reads the Teacher's source settings, verifies the window manifests
and frozen Teacher digests, then trains one new `direction-lcr` Student per
fold. It reuses `clip-supervised` and `clip-lcr` from the Student comparison for
TT and SN (five folds each). RE2-OB uses the three rotated controls from the
Teacher's RE2-OB source. With `re2ob` alone, omit `--student-run`.
LCR matches localization logits, pooled context and observed pair relations
with unit weights. The Student uses KPI clipping at ±20 and receives only
node tensors during evaluation.

Use `--check-only` to audit inputs on CPU without training or checking GPU
availability. For a smoke test supply both reduced runs and add `--smoke`.
This uses fold 1 and matches the historical Student budget for each dataset.
To continue an interrupted comparison, repeat the command with
`--resume artifacts/all-direction-student.RUN_ID`.

The output contains `summary.csv` (fold means and standard deviations),
`comparison.csv` (per fold) and `paired_deltas.csv` (new Student minus each
Student control). Rate deltas use percentage points and MRR uses raw differences.
Reused timings reflect the original runs. Teacher timing covers in-process
execution and Student timing includes subprocess startup.

## Direction-Aware Teacher with ranking and edge messages

Use the existing case caches for five TT folds, five SN folds and three RE2-OB
folds. Run from the repository root with the two comparison directories.

```bash
.venv/bin/python -u -m scripts.compare_teacher_ablation all --study rank-edge \
  --source artifacts/all-cases.RUN_ID --re2ob-source artifacts/re2ob-three-fold.RUN_ID \
  --device cuda --epochs 20 --batch-size 16 --seed 42 \
  --lambda-rank 0.5 --rank-margin 0.5
```

All four runs use the previous `direction` model with GRU, separate upstream and
downstream GATv2 stacks, KPI clipping at ±20, node MLP, statistics and context
localization. Use the fixed 0.995 validation F1 floor, the original AdamW settings,
localization weight 1 and no EMA. Repeat the baseline training on each fold.

| Name | D · Hard negative ranking | F · Edge-conditioned messages |
| --- | --- | --- |
| `direction` | Off | Off |
| `direction-rank` | On | Off |
| `direction-edge` | Off | On |
| `direction-rank-edge` | On | On |

- D adds `lambda_rank * mean(relu(margin + hardest_negative - root_logit))`
  to the detection and localization loss. The competing service must be an
  eligible candidate in the same window. Skip normal and unmapped windows,
  masked roots and roots without competitors. The training history records
  the unweighted loss and the number of eligible windows for each epoch.
- F adds a learned projection of the edge attributes to the source value
  before attention aggregation. Each direction and layer has its own projection.
  All heads in that layer share the projection, so averaging the per-head
  attention weights gives the same additive edge term. The TT static-edge
  indicator is retained. Edge values can affect a single-neighbor update.
- For individual `teacher.cli train` commands the new switches are
  `--lambda-rank 0.5 --rank-margin 0.5` and `--edge-conditioned`. Both features
  are disabled by default outside this study. Evaluation restores F from the
  checkpoint. D requires no change to inference.

Use `--smoke --epochs 2` with reduced caches to run the first fold of each app.
Pass `--resume artifacts/all-teacher-rank-edge.RUN_ID` with the same original
arguments after interruption. Completed stages are reused. Each of 52 full runs
has one checkpoint at `<app>/fold-N/training/<name>/best.pt` under the run root.

`summary.csv` and `comparison.csv` report the aggregate and per-fold scores.
The latter includes `raw_top1_errors`, `rank2_windows`, `adjacent_errors` and
`correct_but_missed` on mapped positive windows. Adjacency uses observed calls
in either direction and excludes unobserved static edges. Rank-2 and adjacent
errors can overlap. The gated Top-1 error count equals raw Top-1 errors plus
correct but missed windows. `paired_effects.csv` and `main_effects.csv` give
matched contrasts and their averages. `validation.csv` ranks variants using
only validation metrics, with equal application weights.

## Teacher selection, directional GATv2 and training ablation

Use the validated TT/SN case caches and the **three-fold** RE2-OB comparison root.
Run from the project root. The original input directories are read-only.

```bash
.venv/bin/python -u -m scripts.compare_teacher_ablation all --device cuda \
  --epochs 20 --batch-size 16 --seed 42 \
  --source artifacts/all-cases.RUN_ID \
  --re2ob-source artifacts/re2ob-three-fold.RUN_ID
```

Use `tt`, `sn` or `re2ob` to run one application. For a pipeline check, use
`--smoke --epochs 2 --device cpu` with the reduced caches from both smoke runs.
It processes fold 1 of each app and rejects full caches. For another training
seed, repeat the full command with a different `--seed`. Split seed 42 stays fixed.
To resume, append `--resume artifacts/all-teacher-ablation.RUN_ID` to the original
command. An interrupted training phase starts again. Completed training and test
phases are reused.

Here `D0` means the current full Teacher with GRU, GATv2, D-concat, context,
KPI clipping at ±20, node MLP and statistics. It uses TT-only static edges and
no Edge GRU. Each of the three factors is either off or on.

| Factor | Off | On |
| --- | --- | --- |
| `relative` | Select the highest validation gated MRR above the 0.995 F1 floor, falling back to best F1 | Require validation F1 within 0.005 of its best value across all epochs, then maximize validation gated MRR. Break ties by F1, then earliest epoch. |
| `direction` | One bidirectional GATv2 stack | Separate upstream and downstream two-layer stacks, initialized identically with independent parameters. A learned linear projection combines the outputs, initially averaging them. |
| `stable` | Constant LR 0.001, no EMA, localization weight 1 | One epoch of linear warmup, cosine decay to 0.0001, EMA decay 0.99 and localization weight 2. Both validation and saved checkpoints use EMA weights. |

The direction channel precedes TT's static-edge indicator. Forward edges carry
caller messages to callees. Reverse edges carry callee messages to callers.
The directional model has more parameters. A comparison with the baseline
also measures this capacity change. The stable factor measures the combined
training recipe. Its components can be varied independently in `teacher.cli train`
using `--cosine-lr --warmup-epochs 1`, `--ema-decay 0.99` and `--lambda-loc 2`.
EMA uses an arithmetic average for the initial updates until the decay bound applies.
Use `--direction-aware` and `--relative-f1-tolerance 0.005` for the other factors.

Each pair of selection policies shares a single training history. Each epoch's
threshold comes from validation F1. The chosen weights retain their own threshold.
For five TT folds, five SN folds and three RE2-OB folds this gives 52 training
runs and 104 evaluations. The runner processes RE2-OB, SN and TT in that order.

- `comparison.csv` lists per-fold metrics and checkpoint paths. Count training time
  once per app, fold and `shared_training`. The paired rows share this time.
- `summary.csv` gives means and sample standard deviations by app and variant.
- `paired_effects.csv` compares one factor on and off at a time. Filter on
  `off=D0` for changes from the baseline. `main_effects.csv` averages all matched
  contrasts for each factor per app. Rate deltas are in percentage points.
- `validation.csv` ranks variants by validation gated Top-1, then gated MRR, then F1,
  averaging folds within apps before giving apps equal weight.
- Under `<app>/fold-N/training/<shared_training>/`, `fixed.pt` stores the old
  selection and `best.pt` the relative selection. Each can be loaded by the Student.
  The ordinary training CLI keeps its original `best.pt` behavior when the
  relative selection option is omitted.

## D0 Teacher improvements

This experiment crosses three independent switches. All default to off in `teacher.cli train`.
The comparison runs `D0`, `clip`, `mlp`, `stats`, `clip-mlp`, `clip-stats`, `mlp-stats` and `clip-mlp-stats`.

| Switch on the training CLI | Operation |
| --- | --- |
| `--input-clip 20` | Clamp service KPI z-scores to ±20 before the GRU projection, including streaming steps. Leave log, trace, mask and edge channels unchanged. |
| `--node-mlp` | Pass the local GRU state through a shared 64 → 64 → 64 MLP with an intermediate ReLU for the localization branch. GATv2 still receives the original GRU state. |
| `--statistical-shortcut` | Project each service's masked window statistics to 16 features with a linear layer and ReLU. Append these features to the local and graph states before localization and its mean/max pooling. |

Statistics use the original unclipped z-scores so two extreme services can still be ordered.
For each KPI, compute the mean, maximum, population standard deviation, last observed value and range over valid slices, then apply asinh to these five values. Add a presence flag and a centered rank of the mean within the same window. Rank equals the number of lower means minus the number of higher means, divided by the number of other observed services. Ties contribute zero. A missing or lone service gets rank zero. Exclude samples with a missing mask or no training observations for that service and KPI. TT and SN supply 7 KPIs and RE2-OB supplies 8. The input cache and fitted normalization stay unchanged.

All variants use D-concat with context, no Edge GRU, TT-only static edges, seed 42, batch size 16 and 20 epochs by default. The detection head reads pooled graph states. Training remains end to end. All variants share the same fold inputs, initial shared weights and shuffle seed. Every checkpoint stores its own switch settings. Thresholds maximize validation F1. Checkpoints maximize validation gated MRR among epochs reaching F1 of 0.995, with a fallback to validation F1.

```bash
# Full run from raw exports in configs/*.json
.venv/bin/python -m scripts.compare_teacher all --device cuda

# Alternatively, reuse the caches under the previous case comparison root
.venv/bin/python -m scripts.compare_teacher all --device cuda --source artifacts/all-cases.RUN_ID

# Small end-to-end check from raw exports
.venv/bin/python -m scripts.compare_teacher all --device cuda --epochs 1 --folds 1 --limit-per-group 6 --re2ob-smoke-groups 2
```

Use `tt`, `sn` or `re2ob` in place of `all` for individual runs. For a source run, pass the directory containing the application folders. Match its fold and sample limits. For raw data, `--data-root` accepts the parent of all three exports in all mode or a single export in individual mode. Set `--clip-bound` to change the bound in all four clipping variants. Append `--resume artifacts/all-teacher-enhancements.RUN_ID` to the original command to skip completed evaluations and retrain unfinished variants.

The runner executes sequentially on one device. Five TT folds, five SN folds and the fixed RE2-OB split give 88 training and evaluation pairs. The output root contains the following files.

- `summary.csv` and `comparison.csv` give per-app summaries and individual folds.
- `paired_effects.csv` holds four matched on-minus-off contrasts per switch per fold. Filter on `off=D0` for single changes.
- `main_effects.csv` averages those four contrasts and folds per app. Columns ending in `_pp` use percentage points. MRR and forward seconds use absolute differences. The matched contrasts share data and models.
- `<app>/fault_deltas.csv` compares each variant with D0 on matched events by fault type. Check CPU load alongside network delay and loss.
- `validation.csv` ranks the eight variants on full three-app runs only. Average validation gated Top-1 within each app and weight the three apps equally, breaking ties by gated MRR and F1. Keep test metrics out of model selection. These cases have already been used in architecture exploration.

## Nine-model case comparison with D0

Use the same D0 Teacher for all three datasets. The GRU encodes each service and GATv2 uses window-level call statistics with Edge GRU disabled. The localization head concatenates local and graph states with window context. Detection reads the graph states. Only TT adds static edges. Teacher inputs retain service-wise KPI z-scores and log-level counts.

For the [eight-model RE2-OB rotation](RE2OB.md#three-fold-comparison-of-eight-models), use `scripts.compare_cases re2ob --three-fold`. The following nine-model comparison keeps one fixed RE2-OB split.

Each fold trains D0, three Students, Eadro, MODIFy, ART, STAR and OrEdge. The Students share the same node export, architecture, seed and context head.

| Student | Training objective |
| --- | --- |
| `student-supervised` | Detection and localization supervision only |
| `student-distilled` | Supervision and LCR with uniform relation weights |
| `student-distilled-topology` | Supervision and LCR with topology weighting on R, strength 2 |

Both LCR runs use the same frozen D0 checkpoint for localization logits, window context and relations, with weight 1 each and temperature 2 for logits. The topology variant computes influence from observed calls and local Teacher states. It averages endpoint influence per unordered pair and normalizes the resulting weights to mean 1 within each window. The weighting applies only during training. Other distillation terms stay off. The runner checks Teacher digests, paired training settings and relation counts, and verifies that the supervised Student used no Teacher.

| Dataset | Split | Training and test pairs |
| --- | --- | ---: |
| TT | 7:1:2 by injection, five test folds | 45 |
| SN | 7:1:2 by injection, five test folds | 45 |
| RE2-OB | One fixed split with one repetition per service and fault pair in each partition, 30/30/30 cases | 9 |

Run from the repository root. The default command uses the raw paths from the three dataset configs. Use `all --data-root /path/to/parent` if the exports share a parent containing `TT Dataset/`, `SN Dataset/` and `data/`. For a single dataset, `--data-root` points directly at its export.

```bash
.venv/bin/python -m scripts.compare_cases all --device cuda

# Individual runs
.venv/bin/python -m scripts.compare_cases re2ob --device cuda
.venv/bin/python -m scripts.compare_cases sn --device cuda
.venv/bin/python -m scripts.compare_cases tt --device cuda

# Short pipeline check on the first TT/SN folds and two RE2-OB groups
.venv/bin/python -m scripts.compare_cases all --device cuda --epochs 2 --folds 1 --limit-per-group 6 --re2ob-smoke-groups 2
```

The full run uses seed 42, 20 epochs, batch size 16 and 10-second windows with one-second slices and stride. The common manifest fixes window order, labels, service indices and split membership. Each baseline retains its own feature extractor. OrEdge uses latency with a zero channel on TT/SN and latency with call counts on RE2-OB. Eadro and MODIFy use the latency channel from the same cache. ART and STAR share prefix graphs.

All models set the detection threshold on validation F1. D0, both Students, Eadro and MODIFy maximize validation gated MRR among epochs with F1 of at least 0.995 and fall back to validation F1. ART and STAR select the lowest normal validation forecasting MSE. OrEdge selects validation F1 after warmup and reports detection only. MODIFy keeps its learning rate of 0.001. Choose any `--modify-lr` override before starting the experiment.

### Outputs and recovery

The first line prints the new run directory. Keep the original arguments and append `--resume` followed by that directory, for example `.venv/bin/python -m scripts.compare_cases all --device cuda --resume artifacts/all-cases.RUN_ID`. A completed eight-model run from this entry point needs only 11 new Student runs. Keep the existing caches, checkpoints and reports. The runner saves the new variant under `students/lcr-topology/` in each fold and regenerates the tables in place.

Completed phases are skipped. An interrupted training phase restarts that model from scratch and preserves the partial model and log under `incomplete.*`. An interrupted evaluation reuses its completed checkpoint. A failed model command leaves independent models and later folds scheduled. A failed Teacher blocks both distilled Students. The run exits with an error and withholds updated combined tables until all requested results are complete.

For a new single-dataset run with existing inputs, use `--source artifacts/tt-fault-event.RUN_ID` or the analogous SN directory containing all requested `fold-N` caches. RE2-OB expects the directory containing `teacher-cache`, `eadro-cache` with trace counts and `art-graphs`, such as `artifacts/all-cases.RUN_ID/re2ob/fold-1`. Omit `--source` to rebuild all inputs. A new run always trains new weights.

- `summary.csv` has 27 rows for the full run, with validation and test metrics, fold means and sample standard deviations, parameter ranges and timings. RE2-OB has one split and no fold standard deviation. OrEdge ranking fields are empty.
- `comparison.csv` has 99 rows for the full run, including selected epochs, thresholds, seeds and window digests. Training and evaluation times include CLI startup and exclude preprocessing. Forward time sums model forwards over the test set at the selected batch size.
- `topology_deltas.csv` pairs the two LCR runs for each dataset and fold. Each delta equals topology-weighted LCR minus ordinary LCR. Rates use percentage points (`_pp`), MRR uses absolute differences. The table also records the number of eligible service pairs across training windows per epoch and the selected epoch's mean absolute deviation of pair weights from 1. A blank deviation indicates no eligible pairs.
- Each dataset directory also has a `fault_summary.csv` with equal weight per event. Each fold has `split.json`, `validated.json`, `distillation.json`, `events.csv` and `event_results.csv`. Gated rankings count missed alerts as zero on mapped positive windows.

The following TT/SN protocols describe how injections are assigned. The original shell runner uses the graph-only localization head. Use `scripts.compare_cases` for D0.

## TT and SN event coverage

Each root service has exactly one CPU load, one network delay and one network loss injection. Both protocols expose training to all three fault types and all root services. Each tested service and fault-type combination is unique to its injection. Measuring performance on a second occurrence of the same combination would require additional independent injections.

## 7:1:2 by event with five test folds

Keep two training fault types for every validation or test service. For example, if payment delay is in test, payment CPU load and payment packet loss are both in training. Other services provide training examples of delay. Validation and test use distinct subsets of roots within a fold.

1. Shuffle the root services with the configured seed. Within each group of five roots, permute the three fault types together and deal the ordered injections cyclically across five test folds. This balances type counts and keeps the three events of a service in distinct test folds.
2. For a given fold, select validation roots from those outside its test set, preferring mapped roots. Assign one event per selected root. Cover all three types, giving extra validation slots to types with fewer test cases. Use all remaining events for training. The audit checks all three fault types have localization labels in every split.
3. Rotate a contiguous 20% test interval through each known normal run. Use the following 10% for validation, wrapping to the beginning in fold 5. Train on the remainder. Keep only windows fully inside their assigned interval or injection. As in the three-fold protocol, refit preprocessing and models per fold.

The target ratio applies to whole injections and normal-run duration. Rounding and boundary windows affect realized counts. With seed 42 the raw exports produce the following counts.

| Dataset | Folds | Train / validation / test events | Test windows | Mapped positive test windows |
| --- | --- | --- | ---: | ---: |
| TT | 1–4 | 57 / 8 / 16 | 12,661–12,664 | 9,440 |
| TT | 5 | 56 / 8 / 17 | 13,255 | 10,030 |
| SN | 1–4 | 25 / 4 / 7 | 1,602–1,605 | 660–770 |
| SN | 5 | 24 / 4 / 8 | 1,718 | 880 |

Only a subset of roots fits into each validation or test set. Across the five test folds, all 81 TT events and 36 SN events appear once. SN includes three unmapped `nginx-thrift` events for detection only. Use the same training settings for all folds and reserve test scores for reporting.

## Original 1:1:1 allocation with three test folds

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

Use the five-fold protocol for more training data per service.

```bash
DEVICE=cuda EVENT_RATIO=7:1:2 FOLDS="1 2 3 4 5" bash scripts/compare_fault_event.sh sn
DEVICE=cuda EVENT_RATIO=7:1:2 FOLDS="1 2 3 4 5" bash scripts/compare_fault_event.sh tt
```

Omit `EVENT_RATIO` to reproduce the original three-fold protocol.

```bash
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh sn
DEVICE=cuda FOLDS="1 2 3" bash scripts/compare_fault_event.sh tt
```

Defaults are fold 1, seed 42, 20 epochs and batch size 16. Set `DATA_ROOT` for a different raw dataset directory or `PYTHON_BIN` for a different Python executable. The script accepts `DEVICE`, `EPOCHS` (at least two), `BATCH_SIZE` and `MIN_VALIDATION_F1`. To reuse a completed preparation for one fold, set `PREPARED_DIR` to its `fold-N` directory containing `cache/`, `modalities/` and `graphs/`. Match `FOLDS=N` and `LIMIT_PER_GROUP` to that preparation. Use a clean invocation without a limit for reported experiments.

The canonical preprocessing options are `teacher.cli preprocess --protocol eadro --split-policy fault-event --event-ratio 7:1:2 --event-fold N`. Eadro inherits the assignment via `--window-cache`. Prepared caches must match the chosen ratio. Each fold trains new weights and selects thresholds on validation F1. All test evaluations use the saved threshold and checkpoint.

| Models | Inputs and selection |
| --- | --- |
| Teacher | GRU and edge-aware GATv2, context localization, static prior on TT only, service-wise KPI z-scores and log level counts. Edge GRU is disabled. |
| Supervised and distilled Students | Identical node inputs and context head. LCR uses localization logits, window context and pairwise relations from the frozen Teacher of this fold. Influence weighting and temporal distillation are off. |
| Eadro and MODIFy | Shared modality cache with SciPy Hawkes and up to 32 templates plus an unknown bucket. |
| ART and STAR | Shared prefix graphs. Train on normal windows and select the lowest normal validation forecasting MSE. |
| OrEdge | Detection only. Uses the same modality cache and 32-template cap with `latency-zero` traces. Standalone runs may use different caps. Select by validation F1 after reconstruction warmup. |

Teacher, both Students, Eadro and MODIFy maximize gated MRR among checkpoints with validation F1 at least 0.995. If none qualify, they maximize validation F1. Keep this rule fixed across folds and avoid choosing hyperparameters or the best fold from test scores.

## Local and graph features for localization

This experiment tests which representation should feed the service ranking head. A is the supervised Student. B through E all compute detection from the post-GATv2 mean and max. They share the baseline graph settings, including the TT dependency prior and disabled Edge GRU. Each model is trained end to end, so the ranking objective can change detection through shared parameters.

| Run | Ranking features per service | Width including mean and max | Parameters on SN / TT |
| --- | --- | ---: | ---: |
| A-student | GRU followed by the Student MLP | 192 | 50,050 / 50,050 |
| B-graph | Post-GATv2 state | 192 | 113,794 / 114,306 |
| C-local | Pre-GATv2 GRU state | 192 | 113,794 / 114,306 |
| D-concat | Concatenated GRU and GATv2 states | 384 | 119,938 / 120,450 |
| E-gated | Per-channel mixture of GRU and GATv2 states | 192 | 120,034 / 120,546 |

The ranking head appends the window mean and max of **its own** features. In C this keeps the ranking computation independent of edges at inference. Only detection trains its graph layers. In E a shared 128 → 32 → 64 MLP with ReLU and a final sigmoid predicts a gate per service and channel. The ranking features are `g * h_local + (1 - g) * h_teacher`. All four Teachers still export the post-graph `h_teacher` for distillation. Select a mode directly with `teacher.cli train --localization-mode graph|local|concat|gated` or set `model.localization_mode` in JSON. Evaluation restores the saved mode. Old checkpoints default to `graph`.

Run from the repository root. The defaults match the previous 7:1:2 experiments with five folds, seed 42, 20 epochs, batch size 16, service-wise KPI scaling, level counts and the same validation F1 floor of 0.995. The runner searches for a unique matching `artifacts/<app>-fault-event.*` directory. It reads each fold's cache, supervised Student and Teacher runs directly. The other baselines may be incomplete.

```bash
.venv/bin/python -m scripts.compare_local_graph sn --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --device cuda
```

- Pass `--source artifacts/<app>-fault-event.<id>` to choose a previous comparison explicitly. Use the directory above `fold-1`.
- Pass `--folds 1` for the first fold only. Use `--retrain-ab` to train all five models on the same cache. Use `--source fresh` to build the caches and train all five from raw exports. This also accepts `--data-root`.
- To continue after a training interruption, repeat the original command with `--resume artifacts/<app>-local-graph.<id>`. Completed evaluations are skipped. An unfinished model restarts from epoch one.

Each command writes `artifacts/<app>-local-graph.<id>/`. Inspect `comparison.csv` for checkpoint paths, validation and test metrics, parameter counts and timing. A and B reuse the original training times when their checkpoints are reused. All forward times cover the entire test set. Use `summary.csv` for fold means and sample standard deviations and `fault_summary.csv` for event-weighted comparisons by fault type. In E, `root_local_gate` averages the gate over channels of the labeled root and then over windows and mapped injections, including missed alerts. It describes mixing coefficients. It does not measure causal importance.

Compare B and C on raw Top-1 to assess ranking without the alert threshold. Compare D and E against both, accounting for their larger parameter counts. Also report gated Top-1 and MRR to include missed detections. Keep all folds and avoid selecting a winning model using test scores.

## Teacher fusion comparison

The second stage compares five localization heads on the same GRU + GATv2 Teacher. For each service, `L` is the GRU state and `G` is the final graph state. Brackets denote concatenation. Each gate is a separate 128 → 32 → 64 MLP over `[L, G]` with ReLU and sigmoid. Its weights are shared across services. Multiplication acts per channel.

| Run | `--localization-mode` | Ranking features | Width with context | Extra parameters over D |
| --- | --- | --- | ---: | ---: |
| D-concat | `concat` | `[L, G]` | 384 | 0 |
| E-gated | `gated` | `g*L + (1-g)*G` | 192 | 96 |
| F1-complementary | `complementary` | `[g*L, (1-g)*G]` | 384 | 6,240 |
| F2-independent | `independent` | `[gL*L, gG*G]` | 384 | 12,480 |
| F3-residual | `residual` | `[(1+gL)*L, (1+gG)*G]` | 384 | 12,480 |

F1 keeps both branches separate after complementary gating. F2 allows both branches to be suppressed or retained together. F3 scales each input by a factor from 1 to 2. F2 and F3 start with identical trainable weights at the same seed. Each head appends the mean and max of its ranking features within that window. Detection and the exported `h_teacher` still use G. End-to-end training can change detection through shared gradients.

```bash
.venv/bin/python -m scripts.compare_local_graph sn --stage fusion --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --stage fusion --device cuda
.venv/bin/python -m scripts.compare_local_graph re2ob --stage fusion --device cuda
.venv/bin/python -m scripts.fusion_report
```

The runner finds one matching `artifacts/<app>-local-graph.<id>` per application. Keep that directory and the original Teacher caches referenced by each `fold-N/split.json`. D and E use their earlier training times and checkpoints. All five run evaluation again. TT and SN use five 7:1:2 event folds and RE2-OB uses one fixed case split. Static edges remain enabled only for TT. Edge GRU stays off. Training uses seed 42, 20 epochs and batch size 16. Each epoch chooses the detection threshold by validation F1. Checkpoint selection maximizes validation gated MRR among epochs reaching F1 of 0.995, falling back to the best validation F1 if none qualify.

- Specify `--source artifacts/tt-local-graph.<id>` for TT if multiple runs match. Add `--retrain-de` to train all five from the original cache. Use `--source fresh` to rebuild the cache from raw data and train all five.
- Use `--folds 1` for a first TT or SN fold. To resume an interrupted run, repeat the command with `--resume artifacts/<app>-fusion.<id>`. Completed evaluations are skipped. Unfinished models restart training.
- Inspect `artifacts/<app>-fusion.<id>/comparison.csv`, `summary.csv` and `fault_summary.csv`. The root gates average per-channel values over windows, then over mapped events, including missed alerts. F3 reports sigmoid values before adding 1. Gate magnitudes alone do not measure feature contributions.

The cross-application report reads only settings and validation fields in `selection.json` from full runs. If discovery is ambiguous, pass three explicit directories to `scripts.fusion_report`. It writes `artifacts/fusion-validation.<id>/validation.csv` and `inputs.csv`. First average folds within each app, then give each app equal weight. The report sorts by mean validation gated Top-1, breaking ties with gated MRR and then F1. Review the weakest application and the fold standard deviations alongside the means. RE2-OB has no fold variance estimate.

Use this comparison for exploratory design selection. The same TT/SN injection can appear in validation in one fold and in testing in another. Earlier experiments also used these test splits. For a confirmatory result, freeze the design before evaluating new held-out cases or use nested selection inside each outer training partition.

## Read the eight-model outputs

Each invocation creates `artifacts/<app>-fault-event.<id>/`. Keep TT and SN separate.

- `comparison.csv` records one row per model and fold. `summary.csv` gives unweighted means and sample standard deviations across the folds in this invocation. These describe variation across held-out events with a fixed seed. A full rotation checks that every event was tested exactly once.
- `fault_summary.csv` averages per-event metrics by model and fault type and includes an `all` row. Each injection has equal weight. Unmapped injections only contribute to detection. Use this table to compare complete rotations when folds have different sizes. Generate it for an existing three-fold run with `python -m scripts.fault_event_report summary <run-directory>`, which also regenerates the two aggregate CSV files.
- `fold-N/events.csv` and `split.json` give event assignments, class counts, coverage and the source window digest. `fold-N/event_results.csv` records whether each injection triggered any alert and the fractions or mean scores over its windows.
- Compare detection F1 and average precision over all test windows. Report event recall separately. An event is detected if any of its positive windows triggers an alert. Raw localization metrics use all mapped positive windows. Gated Top-K and MRR use the same denominator and score missed alerts as zero. OrEdge has empty ranking fields.
- Compare distilled and supervised Students within the same fold before averaging their differences. Inspect results by service and fault type in the event file. Overlapping windows from one injection are correlated.
- Training and full evaluation times measure the corresponding CLI processes excluding preprocessing. Forward time sums model forwards over the entire test set at the configured batch size. Measure online latency separately.
