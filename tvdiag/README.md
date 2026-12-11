# TVDiag for known-incident diagnosis

TVDiag takes a window already selected as an incident and returns a ranked list of candidate root services and a distribution over fault types. For offline training and evaluation, the existing TT/SN manifest selects windows with `y=1` and exactly one injection event. For deployment, an alert, an external detector, or the operator selects the window. The diagnosis command uses only telemetry, graph structure and service identifiers, and always returns a diagnosis for the supplied window.

## Train on Jaeger instances and FastText alerts

Use the existing environment, then install the original FastText Python package in it. The second command builds the old release with its required build tools already installed.

```bash
.venv/bin/python -m pip install 'pybind11<3' setuptools wheel
.venv/bin/python -m pip install --no-build-isolation 'fasttext==0.9.2'
```

The default raw preprocessing creates one graph per eligible, single-injection interval and keeps fault runs together when splitting. Add `--data-root` to the preprocessing command if the raw export is stored elsewhere.

```bash
for app in tt sn; do
  cache="artifacts/$app-tvdiag-instances"
  run="artifacts/$app-tvdiag-native"
  .venv/bin/python -m tvdiag.cli preprocess --config "configs/$app.json" --cache "$cache"
  .venv/bin/python -m tvdiag.cli train --config "configs/$app.json" --cache "$cache" \
    --output "$run/model" --device auto --epochs 20 --batch-size 16
  .venv/bin/python -m tvdiag.cli evaluate --cache "$cache" --checkpoint "$run/model/best.pt" \
    --output "$run/test" --device auto
done
```

Use `preprocess --window-cache PATH_TO_TEACHER_CACHE` to inherit the Teacher's incident windows and split while rebuilding TVDiag features from raw telemetry. The native checkpoint accepts the corresponding native cache. The same `diagnose --window-file FILE` command shown below returns `top_k` with Jaeger instance IDs and `service_top_k` with scores aggregated by service. Native evaluation reports separately on instances with resolved root labels and on all incident windows at the service level. The service score is the highest instance score for that service, and a service absent from a graph counts as a miss. Report the localization denominators when comparing methods.

### Instance and alert mapping

| Raw signal | Treatment |
| --- | --- |
| Jaeger `processes[].serviceName` and process tags | Node ID combines the service and `service.instance.id` or `hostname`. Completed `CHILD_OF` spans supply instance edges, including calls between replicas of the same service. The correlation graph transmits in both directions. |
| Injection record `name` | Match the observed instance name when possible. For a Compose slot-one label, use an exact normalized hostname or a unique observed instance of that service. An unresolved culprit contributes to fault-type evaluation. It is excluded from instance ranking evaluation. For SN, the recorded `nginx-thrift` matches the hostname of the `nginx-web-server` instance. |
| Metrics and logs | TT/SN exports are keyed by service without a replica identifier. Attribute them to a uniquely observed instance of that service in the run. For ambiguous replicas, keep their trace evidence and record that metric and log attribution was unavailable. |
| Metric alerts | Apply the paper's three-sigma test to the last available sample for each KPI and retain the direction and instance ID. |
| Trace alerts | Detect high-latency outliers with Isolation Forest by directed instance pair and operation. Preserve observed HTTP errors, unusual status codes and explicit trace errors. This adaptation uses completed calls and a status-code rule for TT/SN rather than the third-party fork's per-bin error-count models. |
| Log alerts | Fit Drain on training intervals and keep ERROR logs and the rarer half of training templates, as described in the paper. |

Training-window telemetry fits the metric statistics, trace detectors and Drain vocabulary. Separately for each modality, supervised FastText uses the labeled culprit's instance and fault type and labels other instances as normal for embedding training. It augments small classes through nearest-token substitution, with the upstream target of 1,000 documents per embedding class. Set `--fasttext-augment-min 0` for a quick run without document augmentation. Node features sum the learned vectors for distinct alert tokens. Empty documents and unseen tokens add zero. The native cache contains the learned FastText models, per-window graphs, the instance catalog, and `alerts_audit.json` with coverage and out-of-vocabulary counts. Raw feature extraction follows the TVDiag paper on the available TT/SN fields, and the models use these vectors directly as GraphSAGE node inputs. [Paper §4](https://arxiv.org/html/2407.19711#S4) · [Author FastText implementation](https://github.com/WHU-AISE/TVDiag/blob/main/process/events/fasttext_w2v.py) · [TT/SN trace adaptation](https://github.com/xiaowuchanglu/TVDiag_for_gaia_tt_sn/tree/main/extractor)

## Shared-input control

Use the existing project environment. Reuse the **same Teacher cache** as the experiment you want to compare with. If you need a new cache, the following command builds 10-second windows with one-second bins and stride using the chronological `eadro` protocol. The cache uses the configured raw data path. For a local copy, add `--data-root '/path/to/TT Dataset'` or its SN equivalent.

```bash
for app in tt sn; do
  .venv/bin/python -m teacher.cli preprocess \
    --config "configs/$app.json" --cache "artifacts/$app-tvd-windows" \
    --protocol eadro --log-features drain_hawkes
done
```

For an existing cache, replace `artifacts/$app-tvd-windows` with its path. Use `--static-topology` at training time for TT if the comparison uses the existing TT static call prior. Evaluation restores that setting from the checkpoint.

```bash
for app in tt sn; do
  .venv/bin/python -m tvdiag.cli train \
    --config "configs/$app.json" --cache "artifacts/$app-tvd-windows" \
    --output "artifacts/$app-tvdiag/model" --device auto --epochs 20 --batch-size 16
  .venv/bin/python -m tvdiag.cli evaluate \
    --cache "artifacts/$app-tvd-windows" --checkpoint "artifacts/$app-tvdiag/model/best.pt" \
    --output "artifacts/$app-tvdiag/test" --device auto
done
```

Train and evaluate read only the original `data/*.fault-*.json` annotations to join `run:index` to the `fault` value. If the raw records have moved, pass `--data-root` to both commands. Existing TT/SN exports use `cpu_load`, `network_delay` and `network_loss` as labels. A positive window with no eligible root still contributes to fault-type training and evaluation. The fault-type vocabulary is learned from training annotations. A test type absent in training is counted as a classification miss. The data audit records cross-split injection-event overlap inherited from the cache and per-split root and type coverage.

The `file` column in `predictions.jsonl` or `manifest.json` identifies a window for standalone diagnosis. This command uses the feature cache and checkpoint, so it also works after the raw annotation files are moved.

```bash
.venv/bin/python -m tvdiag.cli diagnose \
  --cache artifacts/tt-tvd-windows --checkpoint artifacts/tt-tvdiag/model/best.pt \
  --window-file window_000000.pt --top-k 5 --device auto
```

Load only trusted caches and checkpoints. Training records raw loss terms and counts in `history.json`. The selected checkpoint uses validation MRR, with fault-type macro F1 as a tie-breaker. Evaluation writes `evaluation.json` and `predictions.jsonl`. Root Top-1/3/5 and MRR use incident windows with an eligible root service. Results also show the denominator for roots seen and unseen during training and the number of independent injection events. Fault type is scored over incident windows with a type label and reported with accuracy, macro F1 and weighted precision, recall and F1. For a comparison with Teacher, use its ungated localization metrics on the same positive windows. These scores are conditional on an incident already being selected.

## Source implementation and adaptation

The model follows the authors' modality-specific mean GraphSAGE backbones, max pooling, concatenated node voting for localization and concatenated graph classification for fault type. Metric and trace representations use supervised contrast on the root service. Log representations use supervised contrast on fault type. Cross-modal contrast matches metric-to-trace and metric-to-log representations from the same window. Training adds an on-the-fly view with randomly dropped non-root nodes, preserving the labeled service. Bidirectional calls and self-loops for isolated nodes follow the upstream correlation graph. GraphSAGE uses connectivity and modality features. Teacher edge telemetry remains in its cache, and TVDiag uses service-level trace statistics in the trace branch. See the [paper, §4](https://arxiv.org/html/2407.19711#S4), [author model](https://github.com/WHU-AISE/TVDiag/tree/main/core/model), [author training code](https://github.com/WHU-AISE/TVDiag/blob/main/core/TVDiag.py), and [author augmentation](https://github.com/WHU-AISE/TVDiag/blob/main/core/aug.py).

This is a **shared-input TT/SN adaptation**. The original uses instance-level graph nodes and supervised FastText embeddings of extracted alerts. This implementation uses logical services and separate learned projections over each modality's cached time slices and missingness masks. The Teacher cache supplies KPI normalization, log features and service trace aggregates. The upstream implementation pre-generates node-drop graphs and logs task-affinity measurements. This implementation samples a paired view on each batch and trains the four active loss terms with the paper's uncertainty weighting, using trainable log variances registered with the optimizer. The third-party fork's TT/SN experiments cover fault-type classification, and this adaptation trains both diagnosis heads. [Author alert embedding](https://github.com/WHU-AISE/TVDiag/blob/main/process/EventProcess.py) · [Third-party TT/SN fork](https://github.com/xiaowuchanglu/TVDiag_for_gaia_tt_sn) · [Upstream MIT license](LICENSE.upstream)

Optional overrides can be added as a `tvdiag` object in a copy of the app JSON. For example:

```json
{
  "tvdiag": {
    "epochs": 20,
    "batch_size": 16,
    "node_drop": 0.2,
    "model": {"embedding": 128, "hidden": 64, "graph_out": 32, "layers": 2, "dropout": 0.1},
    "loss": {"temperature": 0.3, "contrast_weight": 0.1, "dynamic_weight": true}
  }
}
```

## Shared-input smoke test

Both apps ran raw preprocessing with Drain/Hawkes, training, checkpoint reload, test evaluation and diagnosis without annotation lookup. CPU, PyTorch 2.2.2, seed 42, batch size 16, two epochs, run-isolated split, 10-second windows and one-second slices. Smoke strides were 180 seconds for TT and 30 seconds for SN to exercise every fault type with few windows. No injection event appeared in multiple splits.

| App | Train / val / test incident windows | Optimizer updates | Test root Top-1 / Top-3 / Top-5 | Test root MRR | Test type macro F1 |
| --- | --- | ---: | --- | ---: | ---: |
| TT | 170 / 68 / 68 | 22 | 38.24% / 44.12% / 48.53% | 0.4541 | 0.7478 |
| SN | 66 / 33 / 32 | 10 | 62.50% / 75.00% / 81.25% | 0.7078 | 0.5188 |

Test root denominators were 68 TT windows (18 events) and 32 SN windows (9 events). All their root services were unseen as positives during training. There were 10 SN validation windows with a usable type label and an unmapped root. These short-run numbers verify the pipeline. Full-stride, full-epoch results require separate runs.

## Instance and FastText smoke test

FastText 0.9.2 and PyTorch 2.2.2 ran locally on CPU. Both apps completed raw alert extraction, the default FastText augmentation, two GraphSAGE training epochs, checkpoint reload and evaluation. A second TT run inherited the previous Teacher smoke cache's windows and used a FastText augmentation minimum of 20.

| Input | Train / val / test incident samples | Resolved test roots | Instance Top-1 / Top-3 / Top-5 | Service Top-1 | Type macro F1 |
| --- | --- | ---: | --- | ---: | ---: |
| TT events | 45 / 18 / 18 | 15 / 18 | 6.67% / 26.67% / 33.33% | 5.56% | 0.2474 |
| SN events | 18 / 9 / 9 | 9 / 9 | 22.22% / 66.67% / 88.89% | 22.22% | 0.5556 |
| TT matched windows | 170 / 68 / 68 | 56 / 68 | 3.57% / 14.29% / 16.07% | 2.94% | 0.1630 |

The Jaeger catalog exposed 19 distinct instances across TT and 12 across SN. There was one observed hostname per traced service in these exports. Missing TT injection targets explain the gap between instance and service denominators. These are short-run results for verification. The event and matched-window rows use different sample units.
