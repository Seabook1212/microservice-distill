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

| Config | Representation weight | Relation weight | Localization logits weight | Context weight | Teacher required |
|---|---:|---:|---:|---:|---|
| `configs/student_supervised.json` | 0 | 0 | 0 | 0 | No |
| `configs/student_representation.json` | 1 | 0 | 0 | 0 | Yes |
| `configs/student_relation.json` | 0 | 1 | 0 | 0 | Yes |
| `configs/student_combined.json` | 1 | 1 | 0 | 0 | Yes |
| `configs/student_logits.json` | 0 | 0 | 1 | 0 | Yes |
| `configs/student_context.json` | 0 | 0 | 1 | 1 | Yes |

The `context` mode enables the context-aware head by default. Set `CONTEXT_LOCALIZATION=1` with `supervised` or `logits` for a matched-head control. Configure loss weights and `teacher_checkpoint` in JSON. The `--teacher-checkpoint` option overrides the configured path. Supervised training needs neither a Teacher checkpoint nor a graph cache:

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
  bash scripts/train_student.sh combined
```

The script creates a fresh output directory, optionally exports nodes, trains, and evaluates. It accepts `PYTHON_BIN`, `DEVICE`, `EPOCHS`, `BATCH_SIZE`, `CACHE_DIR`, `NODE_CACHE_DIR`, and `TEACHER_CHECKPOINT`. Without a checkpoint override, distillation reads `teacher_checkpoint` from the mode config.

For a supervised run on the same windows as a Teacher experiment, pass its cache directory:

```bash
CACHE_DIR=artifacts/tt-full.6sajYN/cache DEVICE=cuda \
  bash scripts/train_student.sh supervised
```

The supervised config runs 20 epochs by default. The first run exports nodes into the new experiment directory. Subsequent supervised runs can set `NODE_CACHE_DIR` to that directory's `nodes` subdirectory and omit `CACHE_DIR`. If both paths are provided, the script verifies that their metadata and split manifest match.

## Losses and alignment

The objective is `L_detection + lambda_loc * L_localization + lambda_repr * L_repr + lambda_rel * L_rel + lambda_logits * L_logits + lambda_context * L_context`.

- Detection and localization reuse the Teacher's `loss_fn`: BCEWithLogits for detection and per-window candidate CE for ground-truth anomalous windows with a mapped single root cause. Batches without valid localization labels still train detection.
- Representation loss is MSE between L2-normalized `h_student` and post-GAT `h_teacher`, over valid nodes. Hidden dimensions must match.
- Relation loss compares cosine similarities on unordered service pairs from `original_edge_index`. It excludes self-loops, duplicate/reversed pairs, out-of-range endpoints, cross-window edges, and invalid nodes. Static supplemental topology edges are never used as relation targets. Batches without valid pairs contribute zero relation loss.
- Localization logits loss matches Teacher and Student softmax distributions over valid candidate services within each labeled anomalous window. It uses KL divergence scaled by the square of `logits_temperature` (2 by default). The `logits` mode keeps detection and localization supervision and adds this term alone.
- Context loss aligns L2-normalized mean/max summaries over valid services, using the squared distance averaged across windows. Teacher summaries use post-GAT embeddings. Student summaries use its GRU and refinement outputs. Both normal and anomalous windows contribute.
- Disabled losses are not computed. Supervised mode does not load a Teacher. Distillation restores the Teacher's architecture, including optional contextual localization and static topology, from its checkpoint. The Teacher runs in `eval()` under `no_grad()`, with all parameters frozen.

Before distillation, the loader checks exact metadata (service order, features, normalization, protocol), source manifest identity, and every training window's feature tensor, service IDs, candidates, labels, and window ID. Each batch also checks the Teacher output's window IDs, membership, service IDs, and node count. Student and Teacher share the same batch node tensor and ordering. Existing Teacher checkpoints do not contain a manifest hash, so their historical split provenance still relies on pairing them with their original cache; new Student checkpoints record the source manifest hash.

Training histories report each unweighted loss and its count, including the eligible labeled windows used for logits distillation. Epoch losses are weighted by these counts. `training_audit.json` reports optimizer updates and verifies that Teacher parameters/buffers and gradients remained unchanged.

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
