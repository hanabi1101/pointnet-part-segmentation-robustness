# PointNet robustness visualizations

This pipeline reads the saved ShapeNet-C condition CSVs, per-category evaluation JSONs, and exported prediction NPZs. It does not load checkpoints, modify result files, train models, or run inference.

## Regenerate

From the repository root:

```bash
python3 visualization/generate_figures.py
```

Requires Python, NumPy, and Matplotlib. PNGs are saved in `visualization/figures/` at 320 dpi. Figure colors and model/run mappings are in `style_config.py`; camera and 2D projection settings are in `camera_views.json`.

## Figures and metrics

- `figures/dataset_overview_2d.png` and `figures/dataset_overview_3d.png` — input points and ground-truth parts for Airplane, Car, Guitar, and Rocket.
- `figures/severity_degradation_curves_by_model.png` — clean-relative mIoU degradation over five severity levels for seven corruption families and four models.
- `figures/category_sensitivity_corruption_heatmap.png` — seven corruption families × 16 categories; each cell averages the clean-relative category mIoU drop over severities 1–5 and models.
- `figures/category_sensitivity_heatmap.png` — per-model category degradation averaged over corrupted conditions.
- `figures/airplane_corruption_examples.png` — 2 × 3 overhead projections of the same Airplane across clean and available corrupted point-cloud exports.
- `figures/selected_corruption_examples.png` — clean/corrupted point-cloud pairs for Car, Airplane, Motorbike, and Skateboard using available saved exports.
- `figures/failure_case_add_global_motorbike.png` — enlarged overhead comparison for the Motorbike `add_global_4` case.
- `figures/failure_case_dropout_local_guitar.png` — Guitar `dropout_local_4` comparison.
- `figures/worst_corruption_airplane.png`, `figures/worst_corruption_car.png`, `figures/worst_corruption_motorbike.png`, `figures/worst_corruption_skateboard.png` — two 2D projections per category of its most damaging saved severity-5 example.
- `robustness_metrics.csv` — per-model clean mIoU, mean corrupted mIoU, mean condition retention, and worst-case mIoU.

Retention is the arithmetic mean of the 35 per-condition ratios `corrupted instance mIoU / clean instance mIoU × 100%`. Worst-case robustness is the minimum instance mIoU over the same 35 corrupted conditions; the corresponding condition is included in the table.

The four `worst_corruption_*.png` figures show GT and all four model predictions for the selected corruption, with each model's per-shape instance mIoU printed above its panel. IoU values are checked against the saved evaluation JSON. Every part ID in these figures has its own distinct color; added ShapeNet-C points (`target=50`, `semantic_mask=false`) are grey. The separate `failure_case_*.png` figures instead highlight misclassified scored points in red.

Each point cloud belongs to one object category, while its colors represent semantic parts within that object (for example, an Airplane is one object category with several part labels). The numeric part IDs are global across ShapeNetPart, so each category has a different fixed subset.

## Saved point-cloud limits

The Airplane grid uses the same source object for clean, jitter, global dropout, local dropout, and global point addition. Scale, rotation, and local point addition have metric results but no saved point-cloud NPZ exports. The selected all-model figures use `add_global_4` for Car and Motorbike, the most damaging available exported condition, and `jitter_4` for Skateboard because rotation is unavailable. No geometry or predictions are synthesized to fill these gaps. Rotation metrics remain included in the severity curves. The original H5 files are unavailable in this checkout.

The Motorbike sample includes 2,048 scored semantic points and 100 unscored inserted points. Its earlier side projection foreshortened the object; the overhead x–y projection shows the full motorcycle and both wheels. Camera settings only change the displayed projection, not XYZ coordinates.
