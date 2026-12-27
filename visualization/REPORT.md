# PointNet Robustness Visualization Update

Figures and metrics were regenerated from saved CSV, JSON, and NPZ evaluation artifacts only. No training, inference, or source-result edits were performed.

## New figures

- `figures/category_sensitivity_corruption_heatmap.png` — rows are the seven corruption families; columns are the 16 categories. Each cell averages clean-relative category mIoU degradation over severities 1–5 and four models.
- `figures/airplane_corruption_examples.png` — 2 × 3 overhead projection of one Airplane source object with all saved corruption point-cloud exports.
- `figures/selected_corruption_examples.png` — clean/corrupted GT comparison for Car, Airplane, Motorbike, and Skateboard. It uses the closest available saved conditions where requested NPZ exports are absent.
- `figures/failure_case_add_global_motorbike.png` — Motorbike `add_global_4` comparison in an enlarged x–y overhead projection.
- `figures/worst_corruption_airplane.png`, `figures/worst_corruption_car.png`, `figures/worst_corruption_motorbike.png`, `figures/worst_corruption_skateboard.png` — GT and all four model part predictions for the selected severity-5 corruptions, using unique part colors.

## Figure captions

**Category × corruption heatmap.** Redder cells indicate larger average clean-relative category mIoU loss; `add_global` is the most damaging family overall, while a few negative cells indicate improved category mIoU under that condition average.
**Airplane corruption panel.** A shared overhead x–z view makes the geometry changes directly comparable. Only saved point-cloud exports are shown; the final cell lists unavailable exports.
**Selected corruption examples.** Each column compares one clean object and its matched corrupted export. Car scale, Motorbike local point addition, and Skateboard rotation exports are missing; the figure uses Car jitter, Motorbike local dropout, and Skateboard jitter, respectively. Airplane uses the requested global point addition.
**Model prediction panels.** Ground truth and all four model predictions share the same corrupted sample and two projections. Each semantic part has a unique color across the four figures; grey marks unscored inserted points. Predictions are colored by predicted part, not by correctness.
**IoU values.** Each model panel reports the saved per-shape instance mIoU for that exact object and corruption, shown as a percentage. Scores are recomputed from the exported predictions and checked against the evaluation JSON; unscored added points are excluded, and absent parts follow the evaluation rule (IoU = 1 when absent from both target and prediction).
**Part labels.** A point cloud belongs to one ShapeNetPart object category at a time (for example, Airplane). The colored `Part 0`–`Part 3` labels are that category's semantic segments (such as body, wings, and tail), not four different object categories. ShapeNetPart uses global part IDs, so each object category has its own fixed subset of IDs.

## Robustness metrics

Retention is the arithmetic mean of the 35 per-condition ratios `corrupted instance mIoU / clean instance mIoU × 100%`. Worst-case robustness is the minimum instance mIoU among the 35 corrupted conditions; the condition is shown for traceability.

| Model | Clean mIoU | Mean corrupted mIoU | Mean retention | Worst-case mIoU | Worst condition |
|---|---:|---:|---:|---:|---|
| Baseline | 80.49% | 73.34% | 91.12% | 51.28% | `add_global_4` |
| Noise | 80.06% | 73.77% | 92.15% | 57.95% | `add_global_4` |
| Dropout | 80.19% | 73.26% | 91.36% | 50.74% | `add_global_4` |
| Both | 79.94% | 72.45% | 90.62% | 46.91% | `add_global_4` |

Machine-readable values: `robustness_metrics.csv`.

## Sample selection and limits

Selected severity-5 model panels: Airplane `add_global_4`, Car `add_global_4`, Motorbike `add_global_4`, and Skateboard `jitter_4`. `add_global_4` had the largest average category IoU drop across models among the saved visual exports for Airplane, Car, and Motorbike.
Requested Car scale and Motorbike local point addition exports are absent, so the panels use the most damaging available exported corruption (`add_global_4`). Skateboard rotation is absent; as requested, the panel uses `jitter_4`.
The Airplane panel uses the same source row for clean, jitter, global dropout, local dropout, and global point addition. Scale, rotation, and local point addition point-cloud exports are absent; those conditions are identified in the final grid cell rather than reconstructed.
The prior Motorbike figure showed a foreshortened side projection. The saved sample contains 2,048 scored semantic points and 100 unscored inserted points; the x–y overhead projection reveals both wheels and the full object. The source points were not truncated.
Rotation metrics remain present in the severity figures, but no rotation-corrupted point-cloud NPZ exists to visually inspect. Camera settings alter only display projection and never rotate XYZ data.
