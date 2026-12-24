# Teacher encoder comparisons

All six variants use the same window cache, data split, supervised losses, mean/max detection pooling, and service ranking. Their encoder settings are independent and live under `model` in the existing JSON configuration. Missing settings select GRU and GATv2. Checkpoints record `model_config` and restore the encoders and the validation threshold automatically. Legacy checkpoints still load with their original state keys. The GRU also retains its single-slice `step` interface.

| Model | `temporal_encoder` | `graph_encoder` |
| --- | --- | --- |
| GRU + GATv2 | `gru` | `gatv2` |
| MambaSL + GATv2 | `mambasl` | `gatv2` |
| Temporal Transformer + GATv2 | `transformer` | `gatv2` |
| GRU + GDT | `gru` | `gdt` |
| GRU + Dune | `gru` | `dune` |
| GRU + DSNN | `gru` | `dsnn` |

Use an existing graph window cache. The comparison script validates the cache once, then trains and tests the six variants serially:

```bash
CACHE_DIR=artifacts/tt-full.6sajYN/cache DEVICE=cuda MIN_VALIDATION_F1=0.995 \
  bash scripts/compare_teacher_encoders.sh tt
```

For a quick verification, use a smoke cache and set `DEVICE=cpu EPOCHS=1`. For SocialNetwork, use its cache and pass `sn`. The script enables the context-aware ranking head for both apps and the static prior for TT. Set `CONTEXT_LOCALIZATION=0` or `STATIC_TOPOLOGY=0` to disable these defaults for the repository configurations. Override epochs or batch size for all variants together via `EPOCHS` or `BATCH_SIZE`. The batch shuffle uses a separate seeded generator, so each encoder receives the same window order per epoch.

Each comparison writes one `comparison.csv` in a fresh directory under `artifacts/`, along with the input manifest hash, per-variant logs, checkpoints, and predictions. The CSV includes detection and ranking quality, train and test times, test forward time, parameters, and peak CUDA allocation during evaluation.

The original validation F1 rule selects the threshold. Checkpoints use validation F1 and gated MRR according to the repository's existing selection policy. Pass the same `--min-validation-f1` to every training command if using the optional F1 floor. Set the same `seed` and `batch_size` in both datasets' configs to repeat at matched settings. Training writes `training.json` and the existing per-epoch `history.json`. Evaluation writes `evaluation.json` and named-service `predictions.json`. Compare detection F1, `gated_top1`, `gated_top3`, `gated_top5`, and `gated_mrr`. The gated ranking denominator is the set of valid positive windows, including missed alarms.

`training_seconds` measures the epoch loop including validation, checkpoint writes and the history write. `test_seconds` measures evaluation from checkpoint load through prediction export. `forward_seconds` sums model calls across the entire evaluated split after batch transfer, with CUDA synchronization around each forward. It is a batch-throughput measurement and excludes data loading, the transfer, and ranking. It should be reported separately from online batch-size-one latency. For each comparison use the same device and batch size, with the program run serially.

## D-concat with Edge GRU

This experiment holds the localization input fixed at the concatenation of the 64-dimensional node GRU state and 64-dimensional post-GATv2 state. The ranking MLP also receives the window mean and max of this concatenation. Detection uses the pooled graph state. Every variant keeps the window-level edge statistics. The optional Edge GRU appends its state to the edge attributes in both GATv2 layers. Static TT links receive zero temporal features. See [Edge GRU experiment](#edge-gru-experiment) below for the nine per-slice features and masking rules.

| Variant | Edge GRU width | Selection |
| --- | ---: | --- |
| D0 | 0 | Default control |
| D1 | 8 | Width sweep |
| D2 | 16 | Default treatment |
| D3 | 32 | Width sweep |

```bash
.venv/bin/python -m scripts.compare_local_graph re2ob --stage edge --device cuda
.venv/bin/python -m scripts.compare_local_graph sn --stage edge --device cuda
.venv/bin/python -m scripts.compare_local_graph tt --stage edge --device cuda
.venv/bin/python -m scripts.fusion_report --stage edge
```

The runner builds fresh caches from the configured raw paths by default. Use `--data-root` to override a path. Earlier fusion caches lack per-slice edge sequences. Keep the cache for each fold to resume or extend a run. Use `--source artifacts/<app>-concat-edge.<id>` to train a new comparison using the caches of a previous fresh edge run.

TT and SN use the [7:1:2 event split](FAULT_EVENT.md) over five folds. RE2-OB uses its [fixed case split](RE2OB.md). Training uses 20 epochs, seed 42, batch size 16, 10-second windows, one-second slices and strides, log level counts, service-wise KPI scaling and static topology only on TT. D0 is retrained on the same cache and uses the same initial shared weights as the variants. All models keep the original validation threshold and checkpoint rules. The training and test commands exclude preprocessing from timing.

Each run writes `artifacts/<app>-concat-edge.<id>/`. The following example extends a completed pair to D0–D3. Replace the directory with the run printed by the first command and retain any nondefault settings.

```bash
.venv/bin/python -m scripts.compare_local_graph re2ob --stage edge --device cuda \
    --resume artifacts/re2ob-concat-edge.XXXXXXXX --edge-sweep
```

Completed models are skipped. Interrupted training restarts from the first epoch of that model. Add `--edge-sweep` on the initial invocation to run all four directly. After all three sweeps, run `.venv/bin/python -m scripts.fusion_report --stage edge --edge-sweep`. This compares widths using validation scores with equal application weights. Pass three explicit result directories if discovery is ambiguous. Smoke runs and partial fold sets are excluded.

- `comparison.csv` includes per-fold parameters, timings, validation and test scores, and counts of test windows with observed calls or a repeated directed pair. `repeated_edge_rate` uses all test windows as the denominator. `fold-N/cache-validation.json` records coverage by split and verifies event isolation.
- `summary.csv` gives fold means and standard deviations. The single RE2-OB split has no fold standard deviation.
- `fault_summary.csv` gives event-weighted scores by fault type. Inspect `network_delay` and `network_loss` on TT/SN and `delay` and `loss` on RE2-OB. `fault_deltas.csv` pairs mapped events by ID and reports variant minus D0. Multiply Top-K differences by 100 for percentage points. Improved, tied and declined counts use each event's gated Top-1 rate. Missed alerts score zero.

## Edge GRU experiment

Run each application independently from the repository root. The script builds one cache from raw telemetry, validates it, then trains and evaluates both Teachers against the same windows. Leave `CACHE_DIR` unset on the first run. Use `DATA_ROOT` to override a configured dataset path.

```bash
DEVICE=cuda bash scripts/compare_edge_gru.sh sn
DEVICE=cuda bash scripts/compare_edge_gru.sh re2ob
DEVICE=cuda bash scripts/compare_edge_gru.sh tt
```

The default comparison uses 10-second windows, one-second slices and stride, log levels, service-specific KPI z-scores, context localization and TT-only static topology. TT and SN follow the existing Eadro random-window experiment. Neighboring windows and fault events can occur in multiple splits. RE2-OB splits by case repetition. The split seed stays fixed when changing the training seed.

Both runs use the same initialization for all common weights, including the original columns of the GATv2 edge projections. The default training settings are `SEED=42`, `EPOCHS=20`, `BATCH_SIZE=16` and `MIN_VALIDATION_F1=0.995`. Each model selects its threshold on validation F1 and prefers gated MRR among checkpoints meeting the F1 floor. If no eligible epoch reaches that floor, selection falls back to validation F1. The saved threshold stays fixed on test.

Each run creates `artifacts/<app>-edge-gru.<suffix>/` with `comparison.csv`, `cache-validation.json`, and separate `baseline/` and `edge-gru/` model and result folders. The CSV reports the full test split's cumulative forward time, including the edge encoder when enabled. Both runs load the same cache including its sequence tensors. The reported test times exclude preprocessing. Inspect `edge_sequence_coverage` per split. `with_calls` counts windows with any real call and `repeated_edge` counts windows with a directed pair observed in at least two distinct slices. A single observed slice permits a learned projection but provides no recurrent transition for that edge.

For a new training seed or width, set `CACHE_DIR` to the first run's printed cache path. The script uses that cache's features, split and smoke limits. Older caches contain only window-level edge summaries and require rebuilding for this experiment. Existing baseline commands and checkpoints still work with their original caches.

```bash
# Example smoke run and repeat with another seed using the same small cache.
DEVICE=cpu EPOCHS=1 LIMIT_PER_GROUP=32 bash scripts/compare_edge_gru.sh sn
# Replace the example suffix with the directory from the first run.
CACHE_DIR=artifacts/sn-edge-gru.XXXXXX/cache SEED=43 EDGE_GRU_HIDDEN=16 DEVICE=cpu EPOCHS=1 \
  bash scripts/compare_edge_gru.sh sn
```

For a small RE2-OB run, set both `RE2OB_SMOKE_GROUPS=2` and `LIMIT_PER_GROUP=8`. Short TT prefixes can lack observed calls entirely. Check coverage before interpreting results.

**Standalone use.** Add `--edge-sequences` to `teacher.cli preprocess`. Pass `--edge-gru-hidden 16` to `teacher.cli train` for the variant or `--edge-gru-hidden 0` for the baseline. In JSON, `model.edge_gru_hidden` defaults to zero. A positive width also enables sequence preprocessing when that config is supplied to both commands. Evaluation and calibration read the width from the checkpoint. Only GATv2 supports this option.

**Feature semantics.** Each observed caller → callee pair has one `[T,9]` sequence in `original_edge_index` order. Bins follow node slice boundaries `(start, end]` and the same call availability timestamps. Features in order are log1p count, log1p mean and p95 latency in ms, error and timeout rates, observed-call, error and timeout masks, and log1p seconds between observed slice ends (zero at the first observation). Each rate uses only calls with a known status for that field. Missing slices stay masked. A stable compaction preserves chronological order and reads the shared unidirectional GRU at the last observed step, skipping gaps. Each directed pair starts with a fresh state in each window.

The encoder projects each slice with Linear + ReLU and appends the final GRU state to the existing message features. With width 16 the GATv2 input has 25 edge channels, or 26 with TT static topology. Reverse messages reuse the real call state and retain the direction flag. Actual reciprocal calls have separate states. Static links receive zeros in all new channels. GATv2 uses these features for attention only. A single incoming message always receives unit softmax weight before dropout. The node GRU, task heads, losses, Teacher outputs and Student inference remain unchanged.

## Encoder details

Each cache item provides `[N, T, 2F]` node input, including normalized features and their observation masks. The legacy 17 base features can be extended with Drain/Hawkes log intensities. The batch concatenates nodes in window order and supplies `batch`, `ptr`, service IDs and the original trace edge index. `h_local` and `h_teacher` have shape `[sum(N), hidden]`. Outputs retain the flat node order and the existing localization and detection interfaces. The loader preserves isolated services. A missing observation is a valid slice with a missing-feature mask. Current caches have fixed sequence lengths. The alternate temporal encoders also accept an explicit `time_valid[N,T]` mask for padded batches.

- **Temporal Transformer.** The original per-slice fusion projection precedes a PyTorch Transformer encoder with sinusoidal time positions, two layers, four heads, pre-normalization, GELU and a feedforward width of twice `hidden`. The final valid slice is the readout. Attention covers the observed window, all of which is available when making the window prediction. Configure `layers`, `heads` and `dropout` inside `model.temporal_options`. [Attention Is All You Need](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
- **MambaSL.** This implementation follows the classification path in §3.3 and the upstream `models/MambaSingleLayer.py` and `layers/MambaBlock.py`. A wider convolution with replicated boundaries replaces the existing per-slice linear projection and operates directly on the concatenated telemetry and masks. It is followed by sinusoidal positions, one selective SSM with a causal depthwise convolution and SiLU gate, and LayerNorm with SiLU. The adaptive readout projects each step to multiple scores, takes their maximum and normalizes over time, then sums the hidden vectors before the class projection. The task heads still belong to the Teacher. Default options are `input_kernel=5`, `conv_kernel=4`, `state_size=16`, `expand=2`, `pool_heads=4` and `use_d=false`. The three flags `timevariant_dt`, `timevariant_b` and `timevariant_c` can be set independently in `model.temporal_options`. This first comparison starts with all three enabled and a fixed input kernel. Upstream tuned these settings per dataset. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4e07dbaa17e8344d5ef752a9668f3be3-Abstract-Conference.html) · [Author code](https://github.com/yoom618/MambaSL)
- **GDT-style.** This follows §2.2's node tokens, standard scaled dot-product attention and learned edge-to-head bias projection. For `caller → callee`, the attention entry is `[callee query, caller key]`. Observed and static edges use the full existing feature vector. Forward and synthetic reverse messages use separate projections. When multiple messages share a cell, their projected biases sum. Pairs without edges have zero edge bias and can attend globally within the window. Padding keys are masked and padding queries are discarded. Set `model.graph_options.shortest_path=true` to add capped directed shortest-hop biases (default cap `max_hops=8`) and a separate unreachable bucket. This uses forward observed and static edges only. The default comparison disables this optional encoding. [Paper and supplement](https://papers.nips.cc/paper_files/paper/2025/hash/f79df6cbc6e5f708440004fad7ef64cc-Abstract-Conference.html)
- **Dune.** The project implements the paper's skew-Hermitian projection and unitary graph propagation. It uses a complex scalar learned from the full edge vector for each real directed edge or static prior in the message adjacency (row callee, column caller). This combines directed propagation with the paper's complex edge weighting in a single operator. Each layer computes `exp(t * ((A - Aᴴ) + i(A + Aᴴ)) / 4)` after incident-degree rescaling. The small service graphs allow a dense matrix exponential, while the author's directed implementation uses Taylor propagation and the undirected experiment is configured with an enhanced edge-feature layer. The project's complex feature mixing, activation and dropout follow this unitary graph operator and are outside its norm-preserving guarantee. Two layers by default, with `step_size=1.0` under `model.graph_options`. Isolated nodes keep their local representations. [Paper](https://proceedings.mlr.press/v306/fesser26b.html) · [Directed source](https://github.com/Weber-GeoML/Dune/blob/main/directed_mpnns/src/complex_valued_layers.py) · [Undirected experiment](https://github.com/Weber-GeoML/Dune/blob/main/undirected_experiments/configs/zinc_UnitaryGCN_enhanced.yaml)
- **Edge-aware DSNN.** Uses diagonal restriction maps, the directed phase from §3, and the residual diffusion update in Eq. 8. For each caller/callee edge, an MLP consumes their current real stalk features and the full edge vector and emits two real diagonal maps. The callee restriction carries the magnetic phase. A reciprocal pair in the forward graph has zero phase, as in the paper's adjacency difference. The code applies the normalized coboundary and its adjoint via indexed sums, with `D + I` normalization as in the upstream augmented diagonal builder. The edge vector in the map MLP is a project adaptation. Set `stalk` (default 4) and `charge` (default 0.25) under `model.graph_options`. The complex representation returns to the Teacher width by concatenating real and imaginary parts. Isolated nodes keep their local representations. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0954a37c03775409e295fb4b99b664c7-Abstract-Conference.html) · [Author code](https://github.com/hakanaktas0/DSNN)

Dune and DSNN select positive-direction edges including static priors, since their operators already propagate evidence between both endpoints. Synthetic reverse messages belong to the GATv2 and GDT input convention. The two complex operators encode direction through skew/phase terms. GATv2 retains its existing edge list and disables added self-loops. GDT includes self-attention, Dune has the exponential's identity component, and DSNN has its own diagonal and residual terms. None of these terms changes the original trace edge index exported by the Teacher.

## Dependencies and source review

The implementations are local PyTorch modules written from the published equations and checked against upstream conventions. The upstream references are the ICLR 2026 publications for MambaSL and DSNN, ICML 2026 for Dune, and NeurIPS 2025 for GDT. The GitHub code references are the public `main` snapshots reviewed on 2026-12-10. No upstream source files are bundled. MambaSL declares MIT, DSNN declares Apache-2.0, and the inspected Dune repository root does not advertise a license. See the linked upstream repositories for reference source.

MambaSL defaults to `model.temporal_options.backend="torch"`. It implements the selective scan recurrence with standard PyTorch operations, and can be used on CPU or with a CUDA PyTorch build. For the optional author-style fused scan, set `backend="cuda"` and install [mamba-ssm](https://github.com/state-spaces/mamba) built against the target CUDA/PyTorch stack. The project's convolution uses PyTorch in either backend, so the causal-conv1d extension is optional. This setting uses fixed-length windows and raises a diagnostic if CUDA or the extension is unavailable. It should be exercised with a one-epoch smoke train on the target GPU before using its timings. Use the same scan backend throughout any given comparison and record it with the results.

## CPU smoke results

Ran all six combinations for one epoch each with the existing real TrainTicket and SocialNetwork smoke caches on Intel macOS with PyTorch 2.2.2 (CPU). The cache uses the run split, 60-second windows, five-second slices and a 30-second stride. Batch size was 16, seed 42, hidden width 64 and context localization enabled. TT used static topology. SN used observed calls.

TT had 21/12/12 train/validation/test windows and six valid test root cause windows across two test fault events. SN had 15/12/12 windows and three valid test root cause windows across two test fault events. Every run updated weights, saved a checkpoint and reloaded it for the fixed-threshold test. Both legacy checkpoint prediction files matched the files generated before the change byte for byte.

| Data | Temporal / graph | Parameters | Det. F1 | Gated Top-1 | Gated Top-3 | Gated Top-5 | Gated MRR | Train (s) | Test (s) | Test forward total (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TT | gru / gatv2 | 114,306 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.40 | 1.35 | 12.4 |
| TT | mambasl / gatv2 | 130,886 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.92 | 1.42 | 57.2 |
| TT | transformer / gatv2 | 156,418 | 0.500 | 0.333 | 0.333 | 0.333 | 0.333 | 1.42 | 1.31 | 19.2 |
| TT | gru / gdt | 108,762 | 0.444 | 0.333 | 0.333 | 0.333 | 0.333 | 1.32 | 1.22 | 13.9 |
| TT | gru / dune | 45,870 | 0.667 | 0.833 | 1.000 | 1.000 | 0.917 | 1.29 | 1.20 | 8.7 |
| TT | gru / dsnn | 47,226 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.29 | 1.21 | 15.4 |
| SN | gru / gatv2 | 113,794 | 0.500 | 0.000 | 0.000 | 0.333 | 0.067 | 1.29 | 1.29 | 6.5 |
| SN | mambasl / gatv2 | 130,374 | 0.800 | 0.667 | 0.667 | 0.667 | 0.667 | 1.38 | 1.29 | 18.1 |
| SN | transformer / gatv2 | 155,906 | 0.800 | 0.667 | 0.667 | 0.667 | 0.667 | 1.25 | 1.34 | 10.3 |
| SN | gru / gdt | 108,754 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.24 | 1.21 | 5.4 |
| SN | gru / dune | 45,866 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.23 | 1.63 | 6.3 |
| SN | gru / dsnn | 47,162 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.28 | 1.31 | 7.3 |

These are execution checks on a small split. The forward column measures a single batch containing the 12 test windows, without a separate warm-up. Full dataset, repeated-seed and target CUDA comparisons remain unmeasured.

Executed commands used `.venv/bin/python` and the loop above with `DEVICE=cpu`, `--epochs 1`, and `artifacts/tt-smoke` and `artifacts/sn-smoke`. Outputs were written under `/tmp/microservice-teacher-validation/`. The regression suite ran with `.venv/bin/python -m pytest -q`.
