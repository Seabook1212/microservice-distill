# Graph-free Student and knowledge distillation

The Student uses the same window sequences, service catalog, feature order, missing-value masks, normalization, and splits as the existing Teacher cache. Its parameters are initialized independently. A shared per-slice FFN and unidirectional GRU encode each service; a shared MLP transforms each service independently into `h_student`. No layer mixes service embeddings before the detection head's per-window mean/max pooling. The localization MLP produces ranking logits, not calibrated per-service probabilities.

`Student.forward(x, node_to_window, valid_node=None)` accepts only node sequences `[total_nodes,T,F]`, window membership `[total_nodes]`, and an optional valid-node mask. It returns `h_local_student`, `h_student`, detection logits, localization logits, and window membership. Windows use contiguous IDs starting at zero and must each contain at least one valid node. Candidate masks restrict localization separately from pooling. An unobserved service remains a valid node, consistent with the Teacher; missing telemetry masks are already part of `x`.

The GRU resets for every fixed window. `Student.step(time_slice, hidden)` exposes the same single-slice encoding semantics as the Teacher. Persistent cross-window state remains outside this evaluation. The optional context-aware localization head scores each service using its embedding and the mean/max-pooled embedding of its own window. It still takes node-only inputs. Default hidden/output dimensions are 64. Set `model.output_dim` to the Teacher hidden dimension for representation or context distillation.

## Cache reuse and graph-free deployment

First export normalized node-only payloads from an existing Teacher cache. This is an offline conversion, not part of Student inference:

```bash
.venv/bin/python -m student.cli export-nodes \
  --cache artifacts/tt-smoke --output artifacts/tt-student-nodes
```

The export reads the existing cached features through `WindowDataset`, preserving the exact normalization and split. The resulting `.pt` dictionaries contain only `x`, `service_id`, `candidate`, `valid_node`, `y`, `target`, and `window_id`. The exported manifest omits edge evidence. A SHA-256 of the original manifest identifies the reused split. Subsequent Student-only training/evaluation loads these payloads, with no graph construction, edge tensor loading, or Teacher checkpoint loading. Export once and reuse the node cache across modes.

The existing `configs/tt.json` and `configs/sn.json` retain their remote server paths. For fresh local preprocessing, use `teacher.cli preprocess --data-root '/path/to/TT Dataset'` (or the SN path), as documented in the README. Do not regenerate splits for each Student experiment. The `run` and chronological `eadro` caches are supported. Rebuild historical randomized `eadro` graph and node caches before training on the chronological split. Full experiments should use the full cache associated with the trained Teacher rather than the historical smoke caches shown here.

## Training modes

[Fault-influence-aware weighting](INFLUENCE.md) is optional and off by default. Set `INFLUENCE=fault` to reweight R in LCR, or P and R when both are enabled. Use `--plan influence` or `--plan influence_repr` in the ablation runner.

The default is **LCR** (localization logits, window context and unordered observed call relations). It uses unit weights, a logits temperature of 2 and a validation F1 floor of 0.995. This is a working default selected on TrainTicket. Check each application independently with the matched ablations below. If no calls are observed, R contributes zero. Check `counts.relation` in `model/history.json`.

`bash scripts/train_student.sh` now defaults to `lcr`. Use `bash scripts/train_student.sh supervised` for the previous no-argument behavior. To reproduce LC with the same checkpoint selection rule, run `MIN_VALIDATION_F1=0.995 bash scripts/train_student.sh context`. The Python training CLI defaults to `configs/student_lcr.json` when `--config` is omitted. Paired comparisons write the distilled run to `lcr/` alongside `supervised/`. Existing `context/` checkpoints remain usable.

| Config | P (representation) | R (unordered) | L (logits) | C (context) | D (directed) |
|---|---:|---:|---:|---:|---:|
| `configs/student_supervised.json` | 0 | 0 | 0 | 0 | 0 |
| `configs/student_representation.json` | 1 | 0 | 0 | 0 | 0 |
| `configs/student_relation.json` | 0 | 1 | 0 | 0 | 0 |
| `configs/student_combined.json` | 1 | 1 | 0 | 0 | 0 |
| `configs/student_logits.json` | 0 | 0 | 1 | 0 | 0 |
| **`configs/student_lcr.json`** | 0 | 1 | 1 | 1 | 0 |
| `configs/student_context.json` | 0 | 0 | 1 | 1 | 0 |
| `configs/student_directed.json` | 0 | 0 | 0 | 0 | 1 |
| `configs/student_context_directed.json` | 0 | 0 | 1 | 1 | 1 |

The `lcr`, `context`, `directed` and `context_directed` modes enable the context-aware head by default. Set `CONTEXT_LOCALIZATION=1` with `supervised` or `logits` for a matched-head control. Configure loss weights and `teacher_checkpoint` in JSON. The `--teacher-checkpoint` option overrides the configured path. Supervised training needs neither a Teacher checkpoint nor a graph cache:

```bash
.venv/bin/python -m student.cli train \
  --config configs/student_supervised.json --nodes artifacts/tt-student-nodes \
  --output artifacts/tt-student-supervised --epochs 1 --device cpu

.venv/bin/python -m student.cli train \
  --config configs/student_combined.json --nodes artifacts/tt-student-nodes \
  --cache artifacts/tt-smoke --teacher-checkpoint artifacts/tt-smoke-model/best.pt \
  --output artifacts/tt-student-combined --epochs 1 --device cpu
```

Replace `tt` with `sn` to run SocialNetwork independently. Omit `--epochs 1` for configured full training. Change the mode config to run either individual distillation ablation. For the existing shell workflow:

```bash
CACHE_DIR=artifacts/tt-smoke NODE_CACHE_DIR=artifacts/tt-student-nodes \
  TEACHER_CHECKPOINT=artifacts/tt-smoke-model/best.pt EPOCHS=1 DEVICE=cpu \
  bash scripts/train_student.sh lcr
```

The script creates a fresh output directory, optionally exports nodes, trains, and evaluates. It accepts `PYTHON_BIN`, `DEVICE`, `EPOCHS`, `BATCH_SIZE`, `CACHE_DIR`, `NODE_CACHE_DIR`, and `TEACHER_CHECKPOINT`. Without a checkpoint override, distillation reads `teacher_checkpoint` from the mode config.

For a supervised run on the same windows as a Teacher experiment, pass its cache directory:

```bash
CACHE_DIR=artifacts/tt-full.6sajYN/cache DEVICE=cuda \
  bash scripts/train_student.sh supervised
```

The supervised config runs 20 epochs by default. The first run exports nodes into the new experiment directory. Subsequent supervised runs can set `NODE_CACHE_DIR` to that directory's `nodes` subdirectory and omit `CACHE_DIR`. If both paths are provided, the script verifies that their metadata and split manifest match.

## Losses and alignment

The objective is `L_detection + lambda_loc * L_localization + lambda_repr * L_repr + lambda_rel * L_rel + lambda_logits * L_logits + lambda_context * L_context + lambda_directed * L_directed`.

- Detection and localization reuse the Teacher's `loss_fn`: BCEWithLogits for detection and per-window candidate CE for ground-truth anomalous windows with a mapped single root cause. Batches without valid localization labels still train detection.
- Representation loss is MSE between L2-normalized `h_student` and post-GAT `h_teacher`, over valid nodes. Hidden dimensions must match.
- Relation loss compares cosine similarities on unordered service pairs from `original_edge_index`. It excludes self-loops, duplicate/reversed pairs, out-of-range endpoints, cross-window edges, and invalid nodes. Static supplemental topology edges are never used as relation targets. Batches without valid pairs contribute zero relation loss.
- Localization logits loss matches Teacher and Student softmax distributions over valid candidate services within each labeled anomalous window. It uses KL divergence scaled by the square of `logits_temperature` (2 by default). The `logits` mode keeps detection and localization supervision and adds this term alone.
- Context loss aligns L2-normalized mean/max summaries over valid services, using the squared distance averaged across windows. Teacher summaries use post-GAT embeddings. Student summaries use its GRU and refinement outputs. Both normal and anomalous windows contribute.
- Disabled losses are not computed. Supervised mode does not load a Teacher. Distillation restores the Teacher's architecture, including optional contextual localization and static topology, from its checkpoint. The Teacher runs in `eval()` under `no_grad()`, with all parameters frozen.

Before distillation, the loader checks exact metadata (service order, features, normalization, protocol), source manifest identity, and every training window's feature tensor, service IDs, candidates, labels, and window ID. Each batch also checks the Teacher output's window IDs, membership, service IDs, and node count. Student and Teacher share the same batch node tensor and ordering. Existing Teacher checkpoints do not contain a manifest hash, so their historical split provenance still relies on pairing them with their original cache; new Student checkpoints record the source manifest hash.

Training histories report each unweighted loss and its count, including the eligible labeled windows used for logits distillation. Epoch losses are weighted by these counts. `training_audit.json` reports optimizer updates and verifies that Teacher parameters/buffers and gradients remained unchanged.

## Directed multi-hop relations

This is a project-specific training objective. Set `lambda_directed` to a positive weight to enable it independently of `lambda_rel`. Existing configs default to zero. The new configs use weight 1, temperature 0.25 and at most two hops. These are starting values. The logits temperature remains independent.

1. Build a binary adjacency per window from observed `original_edge_index` only. Exclude self-loops, padded or invalid endpoints, cross-window edges, synthetic reverse messages and static supplements. A real reverse call is retained. One-hop pairs come from A. Two-hop pairs come from nonzero entries of A² excluding the diagonal and direct calls. Multiple paths count once. A path within a window indicates reachability and may combine calls from different traces.
2. For caller i and destination j use `cos(local[i], final[j])`. The caller state comes from the temporal encoder and the destination state comes from the Teacher graph encoder or Student refinement MLP. Reversing a pair changes both roles. This measures representation similarity, not causal influence or GAT attention. Within each model the two widths must match. The loss introduces no learned projections or new inference parameters.
3. For each caller and hop, divide scores by the temperature, append a fixed zero logit, and apply softmax over eligible destinations and that reference. For A → B → C, A has one destination at each distance. The reference lets a single-destination row provide a gradient. Without it a singleton softmax would always equal one.
4. Average KL(Teacher || Student) over nonempty (window, caller, hop) rows from normal and anomalous training windows. An empty batch of relations contributes zero. `history.json` logs unweighted `directed`, `directed_1hop` and `directed_2hop` losses and row counts. Only the combined loss enters the objective. Zero counts for an entire epoch indicate absent supervision for the corresponding hop.

The implementation uses dense [batch, max services, max services] masks for these small service graphs. The Teacher's final states may incorporate its usual static topology. Validation, test and deployment use only Student node inputs.

## Within-window temporal distillation

The optional temporal loss teaches a Student how service representations evolve within a single window. It works with a frozen GRU + GATv2 Teacher, including the Edge GRU and TT static topology options. All existing Student configurations default to `off`. Setting the temporal weight to zero also skips target generation.

For each selected slice `t`, the Teacher sees normalized node slices through `t` and calls completed in `(start, start + t * slice_seconds]`. It recomputes the edge statistics, reverse messages, optional edge sequences and TT static links for that prefix. Its target is the service representation **after** graph attention. The same full-window checkpoint is applied to shorter prefixes, so early representations may be less reliable. No early detection or localization labels are inferred.

The Student runs its own unidirectional GRU once per window and applies its shared refinement MLP to the selected hidden states. Let `s[t]` and `h[t]` be the resulting Student and Teacher vectors after separate L2 normalization. The training tensor has shape `[total_nodes, K, D]` for K selected steps. All valid services in normal and abnormal training windows participate, including isolated services.

| Mode | Training target | Count per valid service |
| --- | --- | ---: |
| `off` | Original objective | 0 |
| `state` (A) | Mean squared error across features between `s[t]` and `h[t]` at every selected step | K |
| `delta` (B) | Squared L2 distance between `s[t] - s[previous]` and `h[t] - h[previous]` at consecutive selected steps | K − 1 |

Each loss is averaged over its counted items and added as `lambda_temporal * loss`. B compares changes directly, without dividing by elapsed time. The two reductions have different scales. Treat 0.1 as a starting weight and tune each on validation. With P enabled, A also includes the final state already supervised by P. Topology weighting still applies only to P and R. No transition spans windows, and there are no extra parameters or targets at inference.

### Run the three-way comparison

Use a completed `scripts/compare_edge_gru.sh` directory with its original graph cache. Replace the example directory with the actual path for TT, SN or RE2-OB.

```bash
RUN=artifacts/re2ob-edge-gru.XXXXXX
DEVICE=cuda bash scripts/compare_temporal_kd.sh "$RUN"

# Repeat with the paired Teacher without Edge GRU
DEVICE=cuda TEACHER_VARIANT=baseline bash scripts/compare_temporal_kd.sh "$RUN"

# Use every time slice and repeat across three Student seeds
DEVICE=cuda TEMPORAL_STEPS="1 2 3 4 5 6 7 8 9 10" SEEDS="42 43 44" \
  bash scripts/compare_temporal_kd.sh "$RUN"
```

The script runs `student.ablation --plan temporal --test-finalists` with LCPR-topology, LCPR-topology-state and LCPR-topology-delta. The three runs share the split, frozen checkpoint, initialization and shuffle seed within each replicate. Defaults are 20 epochs, batch size 16, seed 42, influence strength 2 and a validation F1 floor of 0.995. The existing selection rule prefers gated MRR among eligible checkpoints and otherwise prioritizes F1. All three test evaluations use their own fixed validation thresholds. Retain the original split caveat for overlapping random TT and SN windows.

The script reads `$RUN/cache` and `$RUN/edge-gru/model/best.pt` by default. Set `CACHE_DIR` if the paired experiment reused an external graph cache. Set both `CACHE_DIR` and `TEACHER_CHECKPOINT` to run without a directory argument. Optionally set `NODE_CACHE_DIR` to an existing matching export.

The first active run needs the original trace data to recover exact prefix quantiles. Use `DATA_ROOT` if the original raw dataset moved. Frozen intermediate targets are stored in a memory-mapped float32 file with shape `[training_windows, services, K-1, D]`. The last step comes from the ordinary full-window Teacher forward pass. The cache is shared across modes and seeds. Set `TEMPORAL_CACHE` to reuse it across commands. Changing Teacher weights, metadata, manifest, static topology or steps requires a new target directory.

Under `artifacts/temporal-kd.*/results/`, inspect `summary.csv` for validation ranking, `validation.csv` for selected-epoch training loss, counts and timings, and `test.csv` for held-out metrics. `prefix_seconds` measures target preparation or reopening. `training_seconds` includes epochs, validation and checkpoint writes and excludes cache construction and alignment checks. Each run stores all epochs and the frozen-Teacher check in `model/history.json` and `model/training_audit.json`.

### Enable one mode on an existing Student configuration

```bash
CACHE_DIR="$RUN/cache" TEACHER_CHECKPOINT="$RUN/edge-gru/model/best.pt" \
  TEMPORAL_MODE=delta TEMPORAL_STEPS="3 6 10" LAMBDA_TEMPORAL=0.1 \
  DEVICE=cuda bash scripts/train_student.sh lcr
```

For `student.cli train`, use `--temporal-mode off|state|delta`, `--temporal-steps 3 6 10`, `--lambda-temporal 0.1`, `--temporal-cache` and `--data-root`. The first three override the top-level JSON keys `temporal_mode`, `temporal_steps` and `lambda_temporal`. Steps are one-based slice indices. Supply at least two strictly increasing indices ending at the final slice. The default 3, 6, 10 gives two changes, from 3 to 6 and from 6 to 10.

## Matched Student experiments

See the [SN screening and three-seed results](../reports/DIRECTED_DISTILLATION.md) for a worked comparison and the TT and RE2-OB smoke checks.

Use a graph cache and its matching Teacher. Point `--nodes` at an existing node export to avoid repeating conversion. The runner exports once if omitted. Give each invocation a fresh output directory. The following example uses the small TT fixture.

```bash
export CACHE_DIR=artifacts/tt-smoke
export TEACHER_CHECKPOINT=artifacts/tt-smoke-model/best.pt
export NODE_CACHE_DIR=artifacts/tt-student-nodes
DEVICE=cpu EPOCHS=1 bash scripts/train_student.sh context_directed

.venv/bin/python -m student.ablation --cache "$CACHE_DIR" --nodes "$NODE_CACHE_DIR" \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" --output artifacts/tt-kd-screen \
  --plan screen --epochs 1 --device cpu
```

For full experiments, use a separate cache and Teacher for each app, omit `--epochs 1` and choose the device. All groups keep the same context-aware localization head, supervision, Student initialization and shuffle order within a seed. The runner uses the dimensions in `student_context_directed.json`, enables each requested loss at weight 1 and disables all others. Equal weights do not imply equal gradient magnitudes. S means supervision alone.

| Plan | Modes | Question |
|---|---|---|
| `core` (default) | S, LC, LCR, D, LCD | Compare the new LCR default with supervision, LC and directed alternatives. |
| `screen` | Core + L, C, P, R, LCP, LCD1, LCDsym, LCPD, LCRD, LCPRD | How do single losses, added relations, hop count and scoring direction affect ranking? |
| `full` | All 32 on/off combinations, including S | What interactions are missed by screening? |
| `--modes S LC LCR R D LCD` | Explicit subset in L, C, P, R, D order | Confirm selected configurations with multiple seeds. |

`LCD1` restricts D to one hop. `LCDsym` averages the two role scores for each pair while retaining directed reachability. This isolates score asymmetry. R and D also differ in their targets and losses, so comparing R with D alone cannot isolate direction.

```bash
.venv/bin/python -m student.ablation --cache "$CACHE_DIR" --nodes "$NODE_CACHE_DIR" \
  --teacher-checkpoint "$TEACHER_CHECKPOINT" --output artifacts/student-kd-confirm \
  --modes S LC LCR R D LCD LCDsym --device cuda --seeds 42 43 44 --test-finalists
```

Each Student seed uses the same frozen Teacher. The default is 20 epochs, batch size 16 and `--min-validation-f1 0.995`. Each epoch uses the validation F1-optimal threshold. Epoch selection prioritizes gated MRR among checkpoints meeting the F1 floor and otherwise prioritizes F1. `validation.csv` records per-seed selected epochs (one-based), metrics and relation coverage. `summary.csv` applies the same selection rule to mean validation metrics and includes sample standard deviations. Exact ties retain plan order. Inspect coverage before interpreting any improvements. The runner requires mapped validation roots.

By default the runner never evaluates test predictions. `--test-finalists` freezes selection first, then writes `test.csv` for the validation winner, included core controls and requested influence comparisons. Individual checkpoints, configs, histories and audits are under `seed-<seed>/<mode>/`. Historical random-window splits can share events and telemetry across splits. Use event-isolated data for claims about unseen incidents.

## Evaluation and node-only inference

Validation threshold selection and checkpoint scoring reuse `threshold_from` and `checkpoint_score`. The default selects validation F1; optional `min_validation_f1` in a Student config applies the existing gated-MRR rule. Test evaluation always restores the selected threshold. Detection, localization, gated Top-K/MRR, and event recall reuse the Teacher definitions. A checkpoint includes model parameters/config, normalization/service metadata, split hash, selected threshold, and validation metrics; it does not embed Teacher weights.

```bash
.venv/bin/python -m student.cli evaluate \
  --nodes artifacts/tt-student-nodes \
  --checkpoint artifacts/tt-student-combined/best.pt \
  --output artifacts/tt-student-combined/results --device cpu
```

For standalone inference, supply JSON containing `x`, `node_to_window`, and `service_id`. Optional `valid_node` and `candidate` default to true. No labels, edges, edge attributes, cache, or Teacher are needed. `x` normally contains the already-normalized features used in training. `--unnormalized` accepts the pre-z-score cached representation and applies the checkpoint's statistics by service ID when applicable. In a `service-zscore` cache, the first seven channels are untransformed KPI slice aggregates, and the other value channels use signed `log1p`. In the default cache, all value channels use signed `log1p`. The second half holds the masks. This flag expects assembled node tensors.

Create a real single-window input from a node-only export:

```bash
.venv/bin/python - <<'PY'
import json
from student.data import NodeDataset
x = NodeDataset('artifacts/tt-student-nodes', 'test')[0]
payload = dict(x=x.x.tolist(), node_to_window=[0]*x.num_nodes,
               service_id=x.service_id.tolist(), candidate=x.candidate.tolist())
with open('artifacts/tt-student-input.json', 'w') as f:
    json.dump(payload, f)
PY
.venv/bin/python -m student.cli infer \
  --checkpoint artifacts/tt-student-combined/best.pt \
  --input artifacts/tt-student-input.json --output artifacts/tt-student-inference.json \
  --device cpu --top-k 5
```

Inference returns window anomaly probabilities, alerts, full candidate rankings mapped to service names, raw ranking logits, and alert-gated Top-K. Service IDs must index the checkpoint catalog and be unique within each window. Service-level inbound/outbound trace statistics remain part of the node input even though no call graph is required.

## Matched efficiency comparison

```bash
.venv/bin/python -m student.benchmark \
  --cache artifacts/tt-smoke --nodes artifacts/tt-student-nodes \
  --teacher-checkpoint artifacts/tt-smoke-model/best.pt \
  --student supervised=artifacts/tt-student-supervised/best.pt \
  --student combined=artifacts/tt-student-combined/best.pt \
  --batch-size 1 --warmup 10 --repeats 30 --device cpu \
  --output artifacts/tt-student-comparison.json
```

Repeat `--student name=checkpoint` for individual ablations. The comparison checks matching test windows/features and reports quality, saved per-model thresholds, parameter counts, and p50/p95 latency in milliseconds per batch on the same hardware. Each batch/model is warmed before repeated measurements, with CUDA synchronization before/after timing. Default batch size is one; if changed, the final batch may be smaller. Input transfer and disk loading are excluded. Student timing uses node-only batches, while Teacher timing includes GAT inference on prepared graphs. Run comparisons without concurrent training workloads.

The repository has offline telemetry preprocessing but no complete online telemetry-to-window entry point. Consequently, this benchmark does not claim end-to-end latency, preprocessing savings, or a measured graph-construction speedup. Both models still require service-level telemetry aggregation. Real-data short-run results and unrun experiments are documented in `reports/STUDENT_SMOKE_REPORT.md`.

## Paired Student clipping experiment

Run from the repository root. Supply a completed `scripts.compare_teacher` run that used a `scripts.compare_cases` source with node exports and supervised results. The runner follows the saved source path and reuses each fold's frozen `clip-mlp-stats` checkpoint.

```bash
.venv/bin/python -u -m scripts.compare_student_clip all \
  --device cuda --teacher-run artifacts/all-teacher-enhancements.RUN_ID \
  --epochs 20 --batch-size 16
```

Use `sn`, `tt` or `re2ob` for a single dataset. Use `--check-only` for a preflight check. Limited Teacher runs require `--smoke` and use fold 1. Repeat the original command with `--resume artifacts/all-student-clip.RUN_ID` to skip completed training and evaluation phases. An interrupted training phase restarts from its first epoch.

Both Students retain the context-aware localization head and apply the Teacher's clip bound to normalized KPI channels before projection. The Student has no statistics branch. Only the LCR run uses a frozen Teacher during training. The Teacher's statistics can influence its localization logits. The context and relation targets use the graph encoder output. This comparison measures the combined effect of LCR.

The runner writes `summary.csv`, `comparison.csv` and per-fold `paired_deltas.csv`. A positive `lcr_gated_top1_delta_pp` means LCR improved gated Top-1 over clipped supervision. A positive `clip_gated_top1_delta_pp` means clipped supervision improved over the previous unclipped supervised result. Historical scores stay blank for a different training budget or device. Per-dataset `fault_deltas.csv` compares LCR to clipped supervision by fault type.

For standalone training, `student.cli train --input-clip 20` enables clipping on `service-zscore` caches. The default is off. The checkpoint stores the bound and the KPI channel count for evaluation, inference and incremental GRU steps.
