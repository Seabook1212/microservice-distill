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

Use an existing graph window cache for each application. The following runs the six combinations per dataset with the current configurations. Edit the cache variables to use full caches. For a smoke run, point them at `artifacts/tt-smoke` and `artifacts/sn-smoke`, use `DEVICE=cpu`, and append `--epochs 1` to the train command. TrainTicket uses the optional static prior consistently across all six models in this example.

```bash
set -e
TT_CACHE=artifacts/tt
SN_CACHE=artifacts/sn
DEVICE=auto
for app in tt sn; do
  topology=()
  if [ "$app" = tt ]; then
    cache="$TT_CACHE"
    topology=(--static-topology)
  else
    cache="$SN_CACHE"
  fi
  for pair in gru:gatv2 mambasl:gatv2 transformer:gatv2 gru:gdt gru:dune gru:dsnn; do
    temporal=${pair%:*}
    graph=${pair#*:}
    out="artifacts/teacher-comparison/$app/$temporal-$graph"
    python -m teacher.cli train --config "configs/$app.json" --cache "$cache" \
      --output "$out" --device "$DEVICE" --context-localization "${topology[@]}" \
      --temporal-encoder "$temporal" --graph-encoder "$graph"
    python -m teacher.cli evaluate --cache "$cache" --checkpoint "$out/best.pt" \
      --output "$out" --device "$DEVICE"
  done
done
```

The original validation F1 rule selects the threshold. Checkpoints use validation F1 and gated MRR according to the repository's existing selection policy. Pass the same `--min-validation-f1` to every training command if using the optional F1 floor. Set the same `seed` and `batch_size` in both datasets' configs to repeat at matched settings. Training writes `training.json` and the existing per-epoch `history.json`. Evaluation writes `evaluation.json` and named-service `predictions.json`. Compare detection F1, `gated_top1`, `gated_top3`, `gated_top5`, and `gated_mrr`. The gated ranking denominator is the set of valid positive windows, including missed alarms.

`training_seconds` measures the epoch loop including validation, checkpoint writes and the history write. `test_seconds` measures evaluation from checkpoint load through prediction export. `forward_seconds` sums model calls across the entire evaluated split after batch transfer, with CUDA synchronization around each forward. It is a batch-throughput measurement and excludes data loading, the transfer, and ranking. It should be reported separately from online batch-size-one latency. For each comparison use the same device and batch size, with the program run serially.

## Encoder details

Each cache item provides `[N, T, 34]` node input, including 17 normalized features and their 17 observation masks. The batch concatenates nodes in window order and supplies `batch`, `ptr`, service IDs and the original trace edge index. `h_local` and `h_teacher` have shape `[sum(N), hidden]`. Outputs retain the flat node order and the existing localization and detection interfaces. The loader preserves isolated services. A missing observation is a valid slice with a missing-feature mask. Current caches have fixed sequence lengths. The alternate temporal encoders also accept an explicit `time_valid[N,T]` mask for padded batches.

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
