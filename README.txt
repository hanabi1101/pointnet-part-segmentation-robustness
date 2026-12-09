Role B | PointNet training | Use A's Python environment (torch + numpy).
This folder includes A's train.py, dataset.py, models and unchanged splits.json.
Run from this folder. Replace RAW_ROOT with the folder containing synsetoffset2category.txt.

python check_B.py "RAW_ROOT"

For A: reuse the supplied baseline. The reference command below is for
reproduction only. Run missing arms from scratch in fresh directories.
python train.py --data "RAW_ROOT" --points 2048 --batch-size 16 --seed 42 --epochs 30 --augmentation baseline --run runs/B_reference
python train.py --data "RAW_ROOT" --points 2048 --batch-size 16 --seed 42 --epochs 30 --augmentation noise --run runs/B_noise_seed42_p2048
python train.py --data "RAW_ROOT" --points 2048 --batch-size 16 --seed 42 --epochs 30 --augmentation dropout --run runs/B_dropout_seed42_p2048
python train.py --data "RAW_ROOT" --points 2048 --batch-size 16 --seed 42 --epochs 30 --augmentation both --run runs/B_both_seed42_p2048

Reuse A's baseline. Compare on the same backend where possible. Record any
hardware/software differences. Use each run's best.pth selected by validation
instance mIoU. Use A's evaluation scripts separately with the new checkpoints.
Reserve ShapeNet-C for final evaluation. Do not augment validation/test inputs.

For C: use shapenet_c_file_inventory.csv from A as the frozen severity map.
All 4 arms use the same 36 files (clean plus 7 families x 5 levels).
File suffix 0..4 maps to display level 1..5. Preserve stored XYZ and point
counts, cast to float32 without resampling or renormalizing. Use each file's
own pid. Feed all points and mask pid=50 only when scoring. Keep raw
ShapeNetPart test and ShapeNet-C clean separate. Compare instance mIoU
within each file. Report noise minus baseline, dropout minus baseline,
both minus noise, both minus dropout and the interaction from Method.tex.
Use jitter and global dropout for matched perturbation types, local dropout
for transfer and the remaining four families for secondary analysis.

Contribution: Implemented paired noise and dropout transforms, verified
point-label alignment and configured the four-arm ablation and severity protocol.

Frozen recipe: after common scale and translation, add Gaussian jitter
(SD 0.01, clip each displacement to [-0.05,0.05]). Independently for each
object sample p uniformly from [0,0.20] and discard positions by Bernoulli(p).
Keep at least one survivor and pad from survivors with replacement. Apply
jitter before dropout in both. The example uses one chair with the same
common transform across panels. Colors denote ground truth parts.
Run python example.py RAW_ROOT to regenerate the PNG and NumPy example.
The training generator advances through scale and translation. A jumped
copy supplies a seed for two child streams without consuming baseline draws.

Evaluation commands for noise (substitute dropout or both as needed):
python train.py --data RAW_ROOT --run runs/B_noise_seed42_p2048 --evaluate test --points 2048 --batch-size 16 --device auto
python shapenet_c_eval.py --data H5_ROOT --run runs/B_noise_seed42_p2048 --device auto --batch-size 16
H5_ROOT contains clean.h5 and the other 35 files. Use Python 3.12, NumPy
2.3.5, torch 2.9.1+cu128, h5py 3.15.1 and Pillow for the example.
A supplied the loader, trainer, splits, PointNet model and evaluator.
B supplies augmentation.py, tests, paired examples, ablation runs and method.
