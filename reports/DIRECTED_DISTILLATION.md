# Directed relation distillation experiments

## SocialNetwork

The full cached SN data used 10-second windows, one-second slices and stride, log levels, service-specific KPI z-scores and the upstream random-window split. The split audit reports that all 2,476 test windows overlap training windows and all 36 test incidents also appear in training. These results measure within-split differences only. They cannot establish generalization to unseen incidents.

| Split | Windows | Positive | Mapped roots |
|---|---:|---:|---:|
| Train | 5,200 | 2,484 | 2,283 |
| Validation | 577 | 273 | 253 |
| Test | 2,476 | 1,203 | 1,094 |

One GRU + GATv2 Teacher was trained on CPU with seed 42. All models used context-aware localization, 20 epochs and batches of 16. All Students used the same 50,050-parameter inference model and 6,500 optimizer updates. Each distilled run verified the frozen Teacher. D used 22,786 one-hop and 12,863 two-hop caller rows per epoch. The same window manifest SHA-256 was used throughout.

`8ebb75c9d94aebc2df278772274f25969647fbde88dfca00dc53bf4da172c8de`

### Screening on validation with Student seed 42

[Mode definitions and commands](../docs/STUDENT.md#matched-student-experiments) describe the five losses and two controls. All active loss weights were 1. A validation F1 floor of 0.995 was used for checkpoint selection, followed by gated MRR. Ranking denominators include all mapped positive windows, including missed alerts.

| Mode | F1 (%) | Gated Top-1 (%) | Gated Top-3 (%) | Gated Top-5 (%) | Gated MRR |
|---|---:|---:|---:|---:|---:|
| S | 100.000 | 97.628 | 100.000 | 100.000 | 0.98748 |
| R | 100.000 | 97.628 | 99.209 | 100.000 | 0.98617 |
| C | 100.000 | 96.838 | 100.000 | 100.000 | 0.98287 |
| D | 100.000 | 96.838 | 98.814 | 99.605 | 0.98024 |
| LCDsym | 100.000 | 96.443 | 99.209 | 99.605 | 0.97905 |
| P | 100.000 | 96.443 | 99.209 | 100.000 | 0.97892 |
| LCPRD | 100.000 | 96.047 | 99.209 | 100.000 | 0.97760 |
| LCPD | 100.000 | 96.047 | 99.209 | 99.605 | 0.97661 |
| L | 100.000 | 96.047 | 99.209 | 99.605 | 0.97632 |
| LC | 100.000 | 95.652 | 98.814 | 99.605 | 0.97497 |
| LCR | 100.000 | 95.652 | 99.209 | 100.000 | 0.97477 |
| LCD1 | 100.000 | 95.652 | 99.209 | 99.605 | 0.97381 |
| LCRD | 100.000 | 95.257 | 99.605 | 99.605 | 0.97365 |
| LCD | 100.000 | 95.652 | 98.814 | 100.000 | 0.97332 |
| LCP | 100.000 | 95.257 | 99.209 | 100.000 | 0.97167 |

### Three Student seeds on validation

The follow-up retained S, LC, D, LCD and two additional controls R and LCDsym. Results use seeds 42, 43 and 44 with a fixed Teacher. Means and sample standard deviations include the screening seed. They describe initialization and shuffle variation on the same split.

| Mode | F1 (%) | Gated Top-1 (%) | Gated Top-3 (%) | Gated Top-5 (%) | Gated MRR |
|---|---:|---:|---:|---:|---:|
| S | 100.000 ± 0.000 | 96.706 ± 0.823 | 99.473 ± 0.456 | 99.868 ± 0.228 | 0.98050 ± 0.00629 |
| R | 100.000 ± 0.000 | 96.443 ± 1.186 | 98.946 ± 0.456 | 99.736 ± 0.456 | 0.97860 ± 0.00798 |
| LCDsym | 100.000 ± 0.000 | 96.311 ± 0.228 | 99.078 ± 0.228 | 99.736 ± 0.228 | 0.97802 ± 0.00090 |
| D | 100.000 ± 0.000 | 96.311 ± 0.456 | 98.814 ± 0.395 | 99.736 ± 0.228 | 0.97702 ± 0.00279 |
| LCD | 100.000 ± 0.000 | 95.652 ± 0.395 | 99.078 ± 0.228 | 100.000 ± 0.000 | 0.97473 ± 0.00232 |
| LC | 100.000 ± 0.000 | 95.652 ± 0.000 | 99.078 ± 0.228 | 99.868 ± 0.228 | 0.97468 ± 0.00049 |

The selected mode on mean validation metrics was **S**.

### Fixed-checkpoint test evaluation

Only the selected mode and the four predefined core controls were evaluated. The thresholds and weights were fixed from validation for each seed. No test score was used to choose a configuration.

| Mode | F1 (%) | Gated Top-1 (%) | Gated Top-3 (%) | Gated Top-5 (%) | Gated MRR |
|---|---:|---:|---:|---:|---:|
| S | 99.958 ± 0.000 | 95.704 ± 0.726 | 99.330 ± 0.321 | 99.848 ± 0.053 | 0.97529 ± 0.00522 |
| LC | 99.958 ± 0.000 | 95.612 ± 0.484 | 98.934 ± 0.190 | 99.817 ± 0.091 | 0.97330 ± 0.00248 |
| D | 99.986 ± 0.024 | 95.551 ± 1.284 | 98.964 ± 0.279 | 99.848 ± 0.106 | 0.97334 ± 0.00766 |
| LCD | 99.958 ± 0.000 | 95.460 ± 0.902 | 99.269 ± 0.183 | 99.848 ± 0.106 | 0.97352 ± 0.00516 |

| Mode | Seed | Epoch (1-based) | Threshold | Test gated Top-1 hits / 1,094 | Test gated MRR |
|---|---:|---:|---:|---:|---:|
| S | 42 | 19 | 0.847936 | 1056 | 0.98094 |
| LC | 42 | 19 | 0.9628 | 1050 | 0.97549 |
| D | 42 | 19 | 0.999151 | 1060 | 0.98155 |
| LCD | 42 | 20 | 0.983577 | 1049 | 0.97616 |
| S | 43 | 20 | 0.170673 | 1044 | 0.97428 |
| LC | 43 | 19 | 0.999976 | 1048 | 0.97380 |
| D | 43 | 16 | 0.260609 | 1044 | 0.97210 |
| LCD | 43 | 17 | 0.997093 | 1051 | 0.97683 |
| S | 44 | 19 | 0.997251 | 1041 | 0.97064 |
| LC | 44 | 17 | 0.0869249 | 1040 | 0.97061 |
| D | 44 | 20 | 0.00027369 | 1032 | 0.96638 |
| LCD | 44 | 17 | 0.987428 | 1033 | 0.96758 |

## Implementation checks

- TrainTicket used a 21-train-window fixture with 133 one-hop and 76 two-hop caller rows for a one-epoch core run. A second 176-train-window fixture had no observed calls and confirmed the zero-loss fallback despite static edges.
- RE2-OB used 32 train windows with 96 one-hop and 32 two-hop caller rows. All 32 combinations ran for one epoch. Neither smoke run supports performance comparisons.
- All checks used CPU. The three-seed evaluation varied Student seeds only. The 15-mode screen does not cover the entire five-loss power set on SN.

