# Robust 3D Point Cloud Part Segmentation under Noise and Missing Points

Can two inexpensive training augmentations help PointNet label the parts of an object when its observed points move or disappear? We trained four models on the same ShapeNetPart split and evaluated each frozen checkpoint on clean objects and seven ShapeNet-C corruption families at five severities.

## Findings

All entries are instance mIoU (%), higher is better. The final column averages the 35 corrupted conditions equally. Clean ShapeNetPart and clean ShapeNet-C use different point representations.

| Training augmentation | Best epoch | Clean validation | ShapeNetPart test | ShapeNet-C clean | Corrupted mean |
|---|---:|---:|---:|---:|---:|
| Baseline | 26 | 83.41 | 80.67 | 80.49 | 73.34 |
| Noise | 30 | 83.31 | 80.10 | 80.06 | 73.77 |
| Dropout | 28 | 83.38 | 80.21 | 80.19 | 73.26 |
| Both | 30 | 83.27 | 79.97 | 79.94 | 72.45 |

Noise training improved mean jitter mIoU from 75.03% to 76.15%. Random dropout training scored below the baseline on both global and local dropout. Combining the two augmentations produced the lowest corrupted mean in this experiment. A single seed and differing hardware backends limit conclusions about small differences. [Detailed results](Results.txt) · [Per-condition metrics and training histories](results/)

## Inference experiments

[Part B rotation voting](B_rotation/) compares six inference strategies on the frozen baseline. Combining outlier filtering with entropy-weighted voting reached 77.63% mean instance mIoU across 35 corruptions. [Full report](B_rotation/output/pdf/PointNet_B_results.pdf)

## Experimental design

- **Inputs and labels.** The network receives XYZ and the known object category and predicts one of 50 part labels. The shared split contains 12,105 training, 1,867 validation and 2,874 test objects. The loader centers each training shape, normalizes it to unit radius, and samples 2,048 positions with replacement.
- **Baseline (Part A).** All arms use uniform isotropic scale in [0.8, 1.25] and translation in [-0.1, 0.1] along each axis.
- **Augmentations (Part B).** Noise adds independent Gaussian coordinate displacements with standard deviation 0.01, clipped to ±0.05. Dropout samples a probability uniformly from [0, 0.20] per object, drops positions independently, then resamples survivors with their labels to restore batch shape. Both applies noise before dropout.
- **Training.** Each model starts from scratch with seed 42 and trains for 30 epochs with batch size 16, Adam, initial learning rate 0.001 and weight decay 0.0001. The checkpoint with the highest clean validation instance mIoU is selected. A used Apple MPS and B used an RTX 5060 Laptop GPU.
- **Evaluation.** ShapeNet-C is reserved for testing. The evaluator keeps each file’s native point count, scores category-valid parts and masks added-point label 50 only in the metrics. Added points still enter inference. These are course-project scores under the documented protocol.

![One training chair under the four augmentation settings](augmentation.png)

## Download the trained models

The [v1.0 release](https://github.com/hanabi1101/pointnet-part-segmentation-robustness/releases/tag/v1.0) contains both team handoffs.

| Download | Contents |
|---|---|
| [Part A handoff](https://github.com/hanabi1101/pointnet-part-segmentation-robustness/releases/download/v1.0/PointNet_A_ShapeNetC_Handoff_English.zip) | Original English handoff with the baseline notebook, source, fixed split, inference checkpoint, history, predictions, plots and evaluation records |
| [Part B handoff](https://github.com/hanabi1101/pointnet-part-segmentation-robustness/releases/download/v1.0/Role_B_Trained.zip) | Three best checkpoints, experiment configurations, histories, smoke-test records, clean and corrupted evaluations, training-input example and methods |

For a quick review, open the [baseline summary](results/A_baseline_seed42_p2048/results_summary.json), [method and design rationale](Method.tex) or [run instructions](README.txt). Metrics in the CSV files are fractions. Multiply by 100 to compare them with the table above.

## Reproduce an experiment

Obtain ShapeNetPart and ShapeNet-C from their respective providers. For the Part B environment use Python 3.12, NumPy 2.3.5, PyTorch 2.9.1 with the appropriate device build, and h5py 3.15.1. Pillow is used for the example image. Part A includes its original requirements in the release.

Run from the repository root. Replace RAW_ROOT with the extracted ShapeNetPart directory containing synsetoffset2category.txt, and H5_ROOT with the directory containing clean.h5 and its corrupted variants.

~~~bash
python check_B.py RAW_ROOT
python train.py --data RAW_ROOT --points 2048 --batch-size 16 --epochs 30 --seed 42 --augmentation noise --run runs/new_noise
python train.py --data RAW_ROOT --run runs/new_noise --evaluate test --points 2048 --batch-size 16
python shapenet_c_eval.py --data H5_ROOT --run runs/new_noise --batch-size 16
~~~

To evaluate a downloaded checkpoint, point the last two commands at its extracted run directory. For a new ablation, choose baseline, noise, dropout or both and a fresh output directory per model.

## Sources and attribution

The team reused the [PointNet implementation by yanx27](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/tree/eb64fe0b4c24055559cea26299cb485dcb43d8dd). See the [upstream license](models/LICENSE) and [source provenance](source_provenance.json). The experiments use [ShapeNetPart](https://shapenet.cs.stanford.edu/ericyi32/research/seg_db/) and the [PointCloud-C benchmark](https://github.com/ldkong1205/PointCloud-C). Obtain the full datasets from the providers under their respective terms.
