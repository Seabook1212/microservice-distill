# Fault-influence-aware distillation

This optional training strategy reweights existing losses. The default LCR Student enables localization logits (L), window context (C) and unordered relation matching (R). Only R changes in LCR. A configuration that also enables representation matching (P) weights both P and R. The supervised objectives, L, C, directed multi-hop loss (D), Student model and node-only inference interface remain unchanged.

## Run on a remote server

Set `CACHE_DIR` and `TEACHER_CHECKPOINT` to the graph cache and corresponding trained Teacher for one application. A compatible existing node export can be reused. The examples below assume those two environment variables are set.

```bash
# Single training run and test evaluation
INFLUENCE=fault INFLUENCE_STRENGTH=2 DEVICE=cuda bash scripts/train_student.sh lcr

# Matched validation screen with an optional final test comparison
.venv/bin/python -m student.ablation \
  --cache "$CACHE_DIR" --teacher-checkpoint "$TEACHER_CHECKPOINT" \
  --output artifacts/tt-influence --plan influence --device cuda \
  --epochs 20 --batch-size 16 --seeds 42 --test-finalists
```

Use a fresh output directory per experiment. For an existing node export, add `--nodes "$NODE_CACHE_DIR"` to the Python command. The shell scripts read `NODE_CACHE_DIR` directly. The `student.cli train` equivalents are `--influence fault --influence-strength 2`. CLI arguments override the corresponding `influence` and `influence_strength` keys in the Student JSON config. The paired comparison script forwards the environment settings to the distilled run only.

| Mode | Weighting | What the comparison measures |
|---|---|---|
| `off` (default) | Uniform | Original LCR baseline |
| `topology` | Two-hop graph influence from Teacher local embeddings | Added value of structural weighting |
| `fault` | Structural influence, node deviations, edge evidence and Teacher detection probability | Added value of fault-related evidence |

`--plan influence` runs LCR, LCR-topology and LCR-fault. Use `--plan influence_repr` to add LCPR, LCPR-topology and LCPR-fault. All active loss coefficients remain 1. Use `--influence-strength` to vary weighting strength, independently of those coefficients. Zero restores the original losses. Choose the strength on validation before using `--test-finalists`, which evaluates every included influence control after freezing selection. Repeat with `--seeds 42 43 44` to assess Student variation with the same Teacher. The original core, screen and full plans still use uniform weights.

Check `validation.csv` for `relation_pairs`, `rel_weight_change` and `repr_weight_change`. The last two are the average absolute distance of the normalized weights from 1 at the selected epoch. The baseline and inactive losses leave these columns blank. Per-epoch values are in `model/history.json` under `mean_abs_weight_change`. A zero change means uniform weighting. A missing value for an enabled term means there were no eligible samples. `summary.csv` ranks validation means using the same F1 floor and gated MRR rule as the existing runner. `test.csv` contains fixed-threshold results per seed when requested.

## How weights are computed

This project adapts [InfGraND, TMLR 2026](https://openreview.net/forum?id=lfzHR3YwlD), §4.1, equations 3–5 and Appendix F. It borrows the two-step linear propagation approximation and the baseline-plus-influence weighting idea in equation 8. The original work also propagates Student input features, weights label supervision and matches neighbor class distributions. Here the graph is available only during training. The Student keeps its original inputs and learns node and relation targets from the frozen Teacher. The additional fault evidence and weighting formulas below are project design choices.

1. **Graph influence.** For each window, symmetrize the observed calls used by R. Exclude invalid endpoints, cross-window calls and self-calls. Merge duplicates and opposite directions. Add identity only for propagation. Compute `H2 = S² H0`, with `S = D^(-1/2) (A + I) D^(-1/2)` and `H0` the frozen Teacher's pre-graph service vectors. Compare each source vector to the propagated target using cosine similarity. Restrict to other services within two hops. Min-max scale per window, normalize the incoming credit for each target, then sum per source and divide by the largest source sum to obtain `g_i`. Ties with no credit use a uniform split among eligible sources. Isolated services get zero structural influence. In topology mode node priority is `g_i` and pair priority is the endpoint mean.
2. **Node deviation.** Compute the RMS of observed, normalized input channels across the window, clipping z-scores to ±6. Convert to `a_i = RMS / (1 + RMS)`. Missing values do not count. An entirely missing service has zero local deviation. This signal measures deviation from training statistics, which can include faults.
3. **Edge evidence.** For an observed edge, use the maximum of available error rate, available timeout rate and `1 - (1 + p50_ms) / (1 + p95_ms)`. The last term describes latency spread. A slow call alone never sets a timeout. Read forward, non-static attributes by matching endpoints inside each window. Take the maximum across both real directions to get `e_ij`, then the maximum incident value `e_i` for each node. Synthetic reversals and static priors do not enter these scores. The frozen Teacher still follows its own graph settings.
4. **Fault weighting.** Let `p` be the Teacher's sigmoid detection output for the window. Set `u_i = (1 + g_i)(a_i + e_i)/4`. Node priority is `p u_i`. Pair priority is `p ((u_i + u_j)/2 + e_ij)/2`. A low detection probability reduces the departure from uniform weights. Neither the event label nor the true root is used to construct priorities. These are heuristics, not estimates of causal impact.
5. **Loss scaling.** For each active loss, set `raw = 1 + strength × priority` and divide by the mean raw weight within that window and loss. Multiply the per-node or per-pair squared error by its weight, then keep the original batch denominator. A single eligible pair always has weight 1. Edgeless windows skip R and can still use local deviations for P. All scores are detached. They are recomputed in training batches using dense window-local matrices, with quadratic memory in the maximum service count. They require no additional inference parameters or deployment-time graph data.
