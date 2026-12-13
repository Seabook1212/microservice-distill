# STAR baseline

This is an independent implementation of STAR for TrainTicket (TT),
SocialNetwork (SN), and RCAEval RE2-OB (Online Boutique). It follows the
paper and public artifact at revision
`7172f4652e1ce9da83637f4d51252b4c6db980f9`. The source snapshot contains no
license file, so this implementation was written in the repository's own
style from the published architecture and checked against the artifact's
operations. [STAR paper](https://arxiv.org/abs/2609.31645) · [Reference artifact](https://github.com/XinhuaMiao/STAR/tree/7172f4652e1ce9da83637f4d51252b4c6db980f9)

## Run on the server

```bash
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/run_star.sh tt
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/run_star.sh sn
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/run_star.sh re2ob
```

The runner reads dataset paths from the existing app configs. Set
`DATA_ROOT` to override the raw data path and `PYTHON_BIN` to override the
default `.venv/bin/python`. For RE2-OB, point to the directory containing the
`re2ob_*` case folders.

For a matched comparison with previous runs, pass the **same Teacher
feature cache**. Supply the existing ART prefix graphs if available to also
reuse the trace preprocessing.

```bash
CACHE_DIR="/path/to/teacher-cache" GRAPHS_DIR="/path/to/art-graphs" \
  DEVICE=cuda bash scripts/run_star.sh re2ob
```

TT and SN default to the comparison's `upstream-random` 10-second windows and
one-second stride. When building a new TT or SN cache, set
`EADRO_WINDOW_CACHE` to match an existing Eadro window manifest.
RE2-OB uses the case-stratified split. The report logs the shared window
identity and split audit. Verify the identity before comparing results.
[RE2-OB protocol](../docs/RE2OB.md)

The runner writes `artifacts/<app>-star.*/`. It includes training history,
`model/best.pt`, test predictions, and `results/evaluation.json` with
detection F1/AP, service Top-K and MRR, gated counterparts, fault-type
metrics, event recall, parameter count, and timings. `forward_seconds`
sums model forward time across test batches, excluding raw preprocessing
and data loading.

`THRESHOLD_POLICY=validation-f1` is the runner default for matched
comparisons. `THRESHOLD_POLICY=evt` uses a threshold fitted on normal
validation scores. Both scoring policies are reported. Model settings
are in [configs/star.json](../configs/star.json) and can be overridden with
`STAR_CONFIG`. For a real-case smoke run, set
`DEVICE=cpu EPOCHS=1 BATCH_SIZE=4 LIMIT_PER_GROUP=8`.
On RE2-OB, add `RE2OB_SMOKE_GROUPS=2` to limit raw parsing to six cases.

The individual commands also support resuming the workflow from caches or
evaluating a saved checkpoint.

```bash
.venv/bin/python -m star.cli prepare --cache "$CACHE" --output "$GRAPHS"
.venv/bin/python -m star.cli train --cache "$CACHE" --graphs "$GRAPHS" \
  --config configs/star.json --output "$MODEL" --device cuda \
  --epochs 20 --batch-size 16 --threshold-policy validation-f1
.venv/bin/python -m star.cli evaluate --cache "$CACHE" --graphs "$GRAPHS" \
  --checkpoint "$MODEL/best.pt" --output "$RESULTS" --device cuda --batch-size 16
```

## Model and comparison protocol

- **TAN.** The artifact runs its adaptive normalization around the
  Transformer for each history slice. The tokens are telemetry channels
  and each token contains the values across services. Convolutions of
  widths 2, 4, and 8 estimate context for the adaptive scale and offset.
  The implementation keeps this axis order and the artifact's
  post-attention denormalization formula, with guards for near-zero
  denominators. Only the attention embedding is padded for catalogs that
  do not divide evenly by the number of attention heads.
- **GRU and SAN.** A per-service GRU reads the resulting time sequence.
  The artifact uses unnormalized DGL GraphConv sums with residuals,
  although the paper describes the encoder as improved GraphSAGE.
  This adaptation implements the sums in PyTorch and calculates SAN's
  in-degree-conditioned statistics separately per window. The ART
  prefix graph only includes callee-to-caller edges observed before the
  prediction target slice.
- **Forecasting.** Model weights are fitted on normal training windows
  with masked squared error. The best normal validation forecast MSE
  selects the checkpoint over the requested number of epochs. The
  final slice is the forecast target. Feature normalization is shared
  with the matched Teacher cache. The author artifact uses different
  instance-level inputs, window construction, and stopping criteria.
- **Detection and localization.** The default STAR artifact sums the
  three largest service deviation vectors without weighting them by
  deviation magnitude. Use the resulting system deviation norm for
  detection and its cosine similarity with each service deviation for
  ranking. This adaptation ranks services on the current window and
  reports alert-gated localization alongside ungated Top-K. The upstream
  standalone localization figures aggregate around known incident
  timestamps. The window protocol instead scores each example with
  telemetry available by its cutoff.
- **Fault types.** Reuse the variance/cosine cut tree on the training
  events' average deviation vectors, with training fault labels assigning
  names to the clusters. Predict from the current window and report the
  labels only when alerted. The generalized Pareto threshold and
  validation F1 threshold use the shared ART evaluation infrastructure.
