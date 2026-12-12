# MODIFy baseline

This PyTorch/PyG implementation follows Zhang et al., [MODIFy, JSS 2026](https://doi.org/10.1016/j.jss.2026.112844) and the [public model reference](https://github.com/WuFengXueYing/MODIFy/blob/main/codes/model.py). The paper uses the Eadro TrainTicket and SocialNetwork datasets. Both apps use their existing repository configurations and raw exports here.

## Run on TrainTicket and SocialNetwork

Run from the repository root with the existing dependencies. TrainTicket and SocialNetwork each get their own cache, checkpoint, and reports.

```bash
for app in tt sn; do
  out="artifacts/modify/$app"
  .venv/bin/python -m modify.cli preprocess --config "configs/$app.json" --cache "$out/cache"
  .venv/bin/python -m modify.cli train --cache "$out/cache" --output "$out/model" \
    --device cuda --epochs 20 --batch-size 16 --seed 42
  .venv/bin/python -m modify.cli evaluate --cache "$out/cache" --checkpoint "$out/model/best.pt" \
    --output "$out/results" --device cuda
done
```

For local data, pass `--data-root '/path/to/TT Dataset'` or the SN equivalent at preprocessing. Use `--device cpu` for a CPU run and `--limit-per-group 8` with `--epochs 1` for a short smoke run. Start full experiments in fresh directories.

**Reuse existing experiments.** If Eadro preprocessing is already complete, skip MODIFy preprocessing and point its `train` and `evaluate` commands to that Eadro cache. This gives both models the same features, services, labels, and split, including the window membership of any existing `upstream-random` run. For a chronological Teacher comparison, pass `--window-cache /path/to/teacher-cache` at preprocessing. This follows the existing Eadro matching command and verifies the exact windows and labels from a chronological Teacher cache built with `--protocol eadro`. If your Teacher used a matched upstream-random Eadro manifest, reuse that Eadro cache directly. The manifest digest is stored as `source_windows`.

Fresh MODIFy preprocessing defaults to the project's chronological Eadro protocol: 10-second windows, one-second slices and stride, held-out fault runs, and disjoint normal time blocks. Choose the same cache, validation policy, seed, epochs, and batch size when comparing experiments. For an Eadro upstream-random comparison starting from raw data, explicitly pass `--split-policy upstream-random` and match its test ratio and seed.

Use `--split-policy run-temporal` to follow MODIFy's within-run train/test cut while keeping the project's 10-second windows and validation holdout. The [five-model runner](../README.md#within-run-temporal-comparison) uses this protocol and one shared window manifest.

## Compare with a completed Teacher run

Pass the original Eadro modality cache and the Teacher run directory. The script verifies the
window manifests and test report, reuses the Teacher's validation F1 floor, and writes a new
`comparison.csv` with detection, localization, and timing metrics.

```bash
DEVICE=cuda EPOCHS=20 BATCH_SIZE=16 bash scripts/compare_modify_teacher.sh \
  artifacts/sn-models.5QkYdm/eadro/cache artifacts/sn-models.5QkYdm/teacher
```

Matching windows controls test membership and labels. MODIFy uses Eadro modality features
and a fixed graph, while Teacher uses its own features and graph construction.

## Model and evaluation

- **Input.** Reuse Eadro's seven KPI channels with training-only per-service z-scores, per-second mean callee latency, and per-window Drain-template Hawkes baseline features. Fresh cache builds keep up to 32 learned templates plus an unknown channel by default. `--max-templates` sets the cap when rebuilding features for both models. The public MODIFy trace builder allocates two channels but fills only channel zero with latency, so the model appends the second zero channel. The SciPy Hawkes estimator is the default. An existing Tick installation can be selected at preprocessing with `--hawkes-backend tick`.
- **Feature extraction.** Separate two-layer, four-head Transformers encode KPI and trace sequences. The log branch projects the per-window vector. The trace branch samples a diffusion step per service-window during training and applies the four-layer 1D convolutional denoiser. It applies the same learned denoiser to clean inputs during validation and test for deterministic checkpoint selection and evaluation. This follows the paper's training-noise description. The public forward samples noise in evaluation as well.
- **Fusion and graph.** The fusion block uses learned 3×3 and 5×5 depthwise convolution weights, sigmoid gating as in the paper, and squeeze-and-excitation. The depthwise convolutions use the public service-grid layout with width one. One four-head GATv2 layer uses fixed directed Eadro TT/SN edges, including the existing self-loops. It takes the maximum across heads and pools nodes with learned attention before the detection and service classification heads.
- **Training.** Use Adam and the published weighted pair of cross-entropy losses, with `--alpha .5` by default. A valid ground-truth root on a positive window activates the localization loss. The default graph width and diffusion schedule use the paper settings (128 and 100 steps). Pass `--graph-hidden 64 --noise-steps 10` for the public artifact's sizes. For a comparison with the paper's training budget, set `--epochs 70 --batch-size 256`. The experiment commands above use the project's 20-epoch budget and matched window protocol in place of the paper's six-second sampling and 70/30 protocol.
- **Evaluation.** Uses the shared Eadro and Teacher validation F1 threshold rule and checkpoint scoring. If the Teacher uses a minimum validation F1 before selecting by gated MRR, pass the same `--min-validation-f1` to training. The selected threshold and parameters are frozen at test time. Outputs include detection Precision/Recall/F1/PR-AUC, unconditional and alert-gated service Top-1/3/5 and MRR, predictions by service name, test wall time, and synchronized model-forward total. The report also includes independent events and coverage of roots seen in training. A second `fixed_argmax` result records the native binary decision.

The architecture is an independent implementation using the repository's existing dependencies. This baseline is a matched-protocol reproduction and its results should be compared under the cache and scoring rules used for the other models.

## Local smoke validation

Both real datasets completed preprocessing, one CPU epoch at batch size 16, and checkpoint reload followed by test scoring. The window manifests and service catalogs matched freshly built Teacher caches, including split assignments and labels. The limit of eight retained windows per run segment yielded 48/24/48 train/validation/test windows for TT and 32/32/40 for SN. All valid roots in these small test slices were absent from their training root labels. These runs validate the pipeline.
