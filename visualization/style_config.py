"""Fixed palettes and run paths for the PointNet visualization rebuild."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

RUNS = {
    "Baseline": "A_shapenetc_seed42_p2048",
    "Noise": "B_noise_seed42_p2048",
    "Dropout": "B_dropout_seed42_p2048",
    "Both": "B_both_seed42_p2048",
}
MODELS = tuple(RUNS)
CATEGORIES = (
    "Airplane", "Bag", "Cap", "Car", "Chair", "Earphone", "Guitar", "Knife",
    "Lamp", "Laptop", "Motorbike", "Mug", "Pistol", "Rocket", "Skateboard", "Table",
)
CORRUPTIONS = (
    "jitter", "scale", "rotate", "dropout_global", "dropout_local", "add_global", "add_local",
)
CORRUPTION_COLORS = {
    "jitter": "#2878B5", "scale": "#55A868", "rotate": "#8172B3",
    "dropout_global": "#C49A00", "dropout_local": "#009E73",
    "add_global": "#D55E00", "add_local": "#CC79A7",
}

# Category IDs are the ShapeNetPart global part IDs from dataset.py. Colors are
# fixed across every view and figure; no plotting-library color cycle is used.
_PART_HEX = (
    "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7",
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77",
    "#CC6677", "#882255", "#AA4499", "#661100", "#6699CC", "#AA4466",
    "#4477AA", "#228833", "#66CCEE", "#AA3377", "#BBBBBB", "#EE7733",
    "#009988", "#EE3377", "#BBBBBB", "#0077BB", "#33BBEE", "#EE7733",
    "#332288", "#009988", "#EE3377", "#E69F00", "#0077BB", "#33BBEE",
    "#EE7733", "#CC3311", "#009988", "#EE3377", "#BBBBBB", "#0077BB",
    "#33BBEE", "#EE7733", "#CC3311", "#009988", "#EE3377", "#BBBBBB",
    "#0077BB", "#33BBEE",
)
PART_COLORS = {part_id: color for part_id, color in enumerate(_PART_HEX)}
ERROR_COLOR = "#D62728"
UNSCORED_COLOR = "#AEB7BF"
INPUT_COLOR = "#596875"
MODEL_COLORS = {
    "Baseline": "#263D50", "Noise": "#2878B5", "Dropout": "#D17A16", "Both": "#A64B43",
}

PARTS = {
    "Airplane": (0, 1, 2, 3), "Bag": (4, 5), "Cap": (6, 7),
    "Car": (8, 9, 10, 11), "Chair": (12, 13, 14, 15),
    "Earphone": (16, 17, 18), "Guitar": (19, 20, 21), "Knife": (22, 23),
    "Lamp": (24, 25, 26, 27), "Laptop": (28, 29),
    "Motorbike": (30, 31, 32, 33, 34, 35), "Mug": (36, 37),
    "Pistol": (38, 39, 40), "Rocket": (41, 42, 43),
    "Skateboard": (44, 45, 46), "Table": (47, 48, 49),
}

SAMPLE_FILES = {"Airplane": "Airplane_01.npz", "Car": "Car_01.npz",
                "Guitar": "Guitar_01.npz", "Rocket": "Rocket_01.npz"}
