# Part B | Rotation voting for PointNet part segmentation

[Full benchmark report](output/pdf/PointNet_B_results.pdf) · [Rotation analysis](output/pdf/Rotation_results.pdf) · [All 36 conditions](tables/conditions.csv)

Can voting over rotated views improve segmentation without retraining? Entropy-weighted voting improved rotation mIoU by **3.74 percentage points** on the frozen PointNet baseline. Adding it to Part A’s statistical outlier removal (SOR) improved rotation by **3.80 points** but lowered the other 30 conditions by **0.47 points** on average.

| Instance mIoU (%) | Original | Mean vote | Weighted vote | SOR | SOR + mean | SOR + weighted |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 80.49 | 79.33 | 79.79 | 80.46 | 79.56 | 79.90 |
| Rotation | 68.87 | 69.87 | 72.61 | 68.86 | 69.94 | 72.66 |
| Other 30 conditions | 74.08 | 73.44 | 73.87 | 78.92 | 78.06 | 78.45 |
| All 35 corruptions | 73.34 | 72.93 | 73.69 | 77.48 | 76.90 | **77.63** |

The combined method gained 0.14 points over SOR across all corruptions (paired 95% bootstrap interval +0.01 to +0.27). It required seven forward passes and took 40.87 ms per clean shape versus 25.88 ms for SOR on an RTX 5060 Laptop GPU. Changes use unrounded scores.

![Change in instance mIoU from adding weighted voting to SOR](figures/voting_effect.png)

## Method

- Use the Part A checkpoint (seed 42, epoch 26) on the original input and six rotations of ±15° about individual Cartesian axes. Keep the native point count and order.
- Restrict probabilities to valid parts of the known category. For each view compute H, the mean point entropy in nats. Average probabilities with equal weights or with weights proportional to exp(−H / 0.1). Predict the most probable part at each point.
- Follow [Part A pooling](https://github.com/nikigao1939057-coder/pointnet-part-segmentation-robustness/tree/38e3810061957d035650123d24940c233b50c218/A_pooling) for SOR. Exclude points whose mean distance to eight neighbors exceeds the shape mean plus one population standard deviation at both alignment pools and the final global pool. Reuse the mask across rigid rotations. Our implementation uses PyTorch distances on the GPU.
- Include added points in inference and entropy. Exclude marker 50 only during scoring. Give jointly absent parts IoU 1. Average across 2,874 shapes per condition and equally across the 35 corruptions. Clean is separate.
- Resample whole objects 3,000 times, preserving paired methods and severity levels. The study is exploratory and uses one checkpoint. Intervals describe object sampling and have no multiple-comparison correction.

![Severity curves for seven corruption families](figures/severity.png)

## Results and verification

- [Family means](tables/families.csv) · [All category means](tables/all_categories.csv) · [Paired differences](tables/paired.csv) · [Timing samples](tables/timings.csv)
- [Rotation summary](tables/summary.csv) · [Rotation by category](tables/categories.csv)
- [Per-object IoUs](tables/results/) are fractions, indexed by HDF5 row. Aggregated scores are percentages. Differences are percentage points.
- [Input hashes](tables/data_audit.json) · [Checkpoint and settings](tables/results/settings.json) · [Comparison with Part A](tables/A_comparison.csv). The largest absolute difference between our original or SOR condition means and Part A was 0.019 points.

## Reproduction

Run from the repository root with Python 3.12. Install a PyTorch build for your device and the packages in [requirements.txt](requirements.txt). See the [project instructions](../README.md) for the Part A checkpoint and ShapeNet-C data. Replace H5_ROOT and CHECKPOINT with local paths. For the independent comparison, clone the Part A fork at the pinned revision below.

~~~bash
git clone https://github.com/nikigao1939057-coder/pointnet-part-segmentation-robustness.git part_a_reference
git -C part_a_reference checkout 38e3810061957d035650123d24940c233b50c218
mkdir -p rerun/tables
python B_rotation/verify_data.py --repo . --data H5_ROOT --out rerun/tables/data_audit.json
python B_rotation/evaluate.py --repo . --data H5_ROOT --checkpoint CHECKPOINT --batch 16 --out rerun/tables/results --all
python B_rotation/benchmark.py --repo . --data H5_ROOT --checkpoint CHECKPOINT --out rerun/tables/timings.csv
python B_rotation/analyze.py --a part_a_reference/A_pooling --base rerun/tables
python B_rotation/report.py --repo . --results rerun/tables/results
python B_rotation/full_report.py --base rerun/tables
~~~

Use a fresh output directory for a new experiment. Append --resume to the full evaluation command to continue with identical data and settings. For a smoke test omit --all and add --limit 16 in a separate output directory. The reports require a full run. To rebuild just the figures and PDFs from the committed tables, run the last two commands with B_rotation in place of rerun.

Changle Li
