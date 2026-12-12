# Eadro reproduction baseline

This package implements Eadro's multi-source anomaly detection and root cause classification with the repository's PyTorch/PyG dependencies. The original work is [Lee et al., ICSE 2023](https://zbchern.github.io/papers/icse23c.pdf). The [official repository](https://github.com/BEbillionaireUSD/Eadro) supplies the public model, preprocessing and fixed service dependencies. This implementation was written against the publication and public `main` reference. It does not bundle an upstream source tree.

## Run

Run these commands from the repository root. The existing app configuration supplies the remote data path. Use `--data-root '/path/to/TT Dataset'` or its SN equivalent for local data.

```bash
app=tt  # Use sn for SocialNetwork.
out="artifacts/eadro/upstream-random/$app"
.venv/bin/python -m eadro.cli preprocess --config "configs/$app.json" --split-policy upstream-random --cache "$out/cache"
.venv/bin/python -m eadro.cli train --cache "$out/cache" --output "$out/model" --device cuda
.venv/bin/python -m eadro.cli evaluate --cache "$out/cache" --checkpoint "$out/model/best.pt" \
  --output "$out/results" --device cuda
```

Set `--device cpu` for a CPU run. Use `--limit-per-group 150` at preprocessing and `--epochs 1 --batch-size 16` at training for a small real-data check. Use a fresh cache and model directory for each experiment. For a matched comparison, use `--split-policy chronological --window-cache path/to/the/Teacher/cache` at preprocessing. The program regenerates the exact windows from raw data and checks service order, window boundaries, split membership, labels and fault event IDs against that Teacher manifest. It inherits the cache's window limit. Use the same batch size, epochs, seed and validation policy as the Teacher when measuring a controlled comparison. The native training defaults are Adam, 50 epochs, batch size 256, learning rate 0.001, and equal task weights.

## Split policies

- `upstream-random` is the default for fresh Eadro preprocessing. Generate all retained local windows first, shuffle them with NumPy's legacy RNG (config seed, default 42), then use the public script's floor-rounded training pool and test size. The default `--test-ratio .3` assigns about 70% to the pool and 30% to test. Within the 70% pool, hold out its final 10% of shuffled windows for validation (about 63/7/30 overall). The original script has no validation step. The additional holdout preserves the randomized test membership and keeps checkpoint selection on validation. The local label and window-boundary rules still apply.
- `chronological` uses whole fault runs and separate normal time blocks. Supplying `--window-cache` selects this policy unless specified explicitly. Older compatible chronological Eadro caches remain usable.
- `run-temporal` takes the last 30% of each run as test by default and holds out the last 10% of the remaining development time for validation. Windows stay inside their assigned partition. Fault events can span a cutoff. Use `--test-ratio` to change the test fraction. The [five-model comparison](../README.md#within-run-temporal-comparison) shares this manifest with all models.
- The per-cache metadata and evaluation report record `split_policy` and `split_audit`. The audit counts test windows with shared telemetry and test fault events that also appear in training. A window-random result can include nearly identical windows from the same event across splits. Report it separately from the chronological result.

[Upstream shuffle implementation](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/align.py#L117-L159)

## Model and protocol

| Component | Implementation |
| --- | --- |
| KPIs | Seven Eadro metrics, kept at one-second resolution, followed by a 64-channel causal convolution and temporal readout |
| Trace | Callee mean duration in milliseconds per second, followed by a separate 64-channel causal convolution and temporal readout |
| Logs | Drain template vocabulary and a multivariate exponential Hawkes fit per service-window. A linear layer embeds the fitted baseline vector into 16 channels |
| Fusion | Concatenate trace, log and KPI embeddings, project to 128 and apply GLU |
| Graph | Fixed TT/SN dependencies from the public release, with its explicit self-loops. Four-head GATv2, max over heads and learned global attention pooling |
| Tasks | Two FC heads on the pooled window embedding. One predicts the normal/anomalous class and one the root service class. The localization loss uses positive windows with a mapped root |
| Split | Ten one-second slices, stride one second. Window shuffle by default, with a separate chronological option. Selection and threshold fitting use validation |

The default temporal readout follows the [public model](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/model.py), using learned per-position scores, tanh and a weighted sum. `--temporal-attention dot-product` uses the publication's scaled dot-product equation and a mean over attended time positions to form one vector. The paper specifies a convolution kernel of 3 and graph width of 128. The public command defaults to 2 and 64, which can be selected using `--kernel-size 2 --graph-hidden 64`.

The local raw export adapter reuses the repository's log filtering, timestamps, trace completion boundaries and service mapping. KPI and callee latency z-scores are fitted separately per service on retained training timestamps. Unobserved metric entries become zero, and zero-filled trace bins participate in trace z-scoring. This avoids using test collection periods for preprocessing statistics. The fixed graph does not use the Teacher's dynamic edge attributes. Drain uses the repository's fixed-depth implementation and redaction, with a training-only vocabulary (up to `--max-templates 32` plus unknown).

The default `scipy` backend fits a multivariate Hawkes baseline and nonnegative excitation with an exponential decay of 3 and L1 regularization on every service-window. Absent template channels are zero. The [public preprocessing](https://github.com/BEbillionaireUSD/Eadro/blob/main/codes/preprocess/single_process.py) uses Tick HawkesADM4 with its default penalties and dummy events in absent channels. Select `--hawkes-backend tick` when a compatible Tick installation is available to use that solver and absent-channel convention. The portable solver and train-only preprocessing are documented differences from the original artifact. The original experiment manifest, processed inputs and checkpoint for Table III are not available in this project.

The evaluator reports detection Precision/Recall/F1/PR-AUC, unconditional and alert-gated Top-1/3/5 and MRR, plus gated NDCG@3/5. A missed alert counts as a miss on every gated metric with the same valid-root denominator. `fixed_argmax` reports the original fixed binary decision as a secondary result. For checkpoint selection using the fixed decision, train with `--threshold-policy argmax`. Default checkpoint selection is the same validation F1 and gated MRR rule as the Teacher. Checkpoints and the Eadro cache are separate from the Teacher and Student formats. Per-run tensors are memory mapped on demand.

## Local validation

Under the chronological policy, both apps completed a one-epoch CPU smoke run at batch size 16 using the exact window manifests of the previous chronological Teacher smoke caches. Each checkpoint was saved, reloaded and evaluated. SocialNetwork also completed a full-data CPU run for 20 epochs at batch size 16, seed 42, with the SciPy backend and the default validation policy.

| Run | Train/validation/test windows | Detection F1 | Top-1 | Gated Top-1 | Gated Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TT smoke | 900 / 450 / 900 | 45.10% | 0.00% | 0.00% | 2.67% |
| SN smoke | 600 / 600 / 750 | 30.51% | 0.00% | 0.00% | 0.00% |
| SN full data, 20 epochs | 3,035 / 1,479 / 3,680 | 80.90% | 0.00% | 0.00% | 23.03% |

The full SN test has 1,650 valid localization windows. All five test root services are absent from training root labels, and the model ranks one of the three seen services first in every valid test window. The full TT window plan also puts all 12 valid test root services outside the 12 seen in training. The evaluator reports this as `root_label_coverage`. These class sets make the current strict chronological protocol an unseen-root test for Eadro's fixed service classifier. The paper describes similar root cause distributions across its training and test periods. The local `data 2` directories contain duplicate telemetry and fault records of `data` (aside from Finder metadata), so including both would duplicate the same events.

Full TT preprocessing was started on CPU and stopped during the per-window Hawkes fits after confirming that the planned test had no seen roots. No full TT accuracy is reported. The Tick backend was unavailable locally.
