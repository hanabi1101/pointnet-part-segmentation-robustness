"""Small, strict readers for the saved PointNet evaluation artifacts."""

import csv
import json
from pathlib import Path

import numpy as np

from style_config import CATEGORIES, MODELS, RESULTS, RUNS


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_condition_metrics():
    """Load condition summaries and return the common clean-relative curves."""
    output = {}
    expected = {"clean"} | {f"{family}_{level}" for family in
                             ("jitter", "scale", "rotate", "dropout_global", "dropout_local", "add_global", "add_local")
                             for level in range(5)}
    for model in MODELS:
        path = RESULTS / RUNS[model] / "shapenet_c" / "condition_metrics.csv"
        rows = read_csv(path)
        by_condition = {row["condition"]: row for row in rows}
        if set(by_condition) != expected:
            raise ValueError(f"{model}: expected 36 ShapeNet-C conditions in {path}, got {len(by_condition)}")
        clean = float(by_condition["clean"]["instance_mIoU"])
        for condition, row in by_condition.items():
            row["instance_mIoU"] = float(row["instance_mIoU"])
            row["degradation_pp"] = 100 * (clean - row["instance_mIoU"])
        output[model] = by_condition
    return output


def load_category_sensitivity():
    """Average clean-minus-corrupted per-category IoU over 35 conditions."""
    result = {}
    for model in MODELS:
        base = RESULTS / RUNS[model] / "shapenet_c"
        clean_path = base / "clean.json"
        clean_json = json.loads(clean_path.read_text(encoding="utf-8"))
        clean = clean_json["per_category_iou"]
        sums = {category: [] for category in CATEGORIES}
        for family in ("jitter", "scale", "rotate", "dropout_global", "dropout_local", "add_global", "add_local"):
            for level in range(5):
                path = base / f"{family}_{level}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                for category in CATEGORIES:
                    sums[category].append(float(clean[category]) - float(data["per_category_iou"][category]))
        result[model] = {category: float(np.mean(values)) * 100 for category, values in sums.items()}
    return result


def load_category_corruption_degradation():
    """Mean clean-relative category IoU drop over severity levels and models."""
    families = ("jitter", "scale", "rotate", "dropout_global", "dropout_local", "add_global", "add_local")
    result = {family: {} for family in families}
    for category in CATEGORIES:
        model_values = {family: [] for family in families}
        for model in MODELS:
            base = RESULTS / RUNS[model] / "shapenet_c"
            clean = json.loads((base / "clean.json").read_text(encoding="utf-8"))["per_category_iou"][category]
            for family in families:
                drops = []
                for level in range(5):
                    data = json.loads((base / f"{family}_{level}.json").read_text(encoding="utf-8"))
                    drops.append(float(clean) - float(data["per_category_iou"][category]))
                model_values[family].append(float(np.mean(drops)) * 100)
        for family in families:
            result[family][category] = float(np.mean(model_values[family]))
    return result


def load_category_worst_saved_conditions():
    """Select the largest mean category drop among exported severity-5 inputs."""
    families = ("jitter", "dropout_global", "dropout_local", "add_global")
    result = {}
    for category in ("Airplane", "Car", "Motorbike", "Skateboard"):
        family_drops = {}
        for family in families:
            drops = []
            for model in MODELS:
                base = RESULTS / RUNS[model] / "shapenet_c"
                clean = json.loads((base / "clean.json").read_text(encoding="utf-8"))["per_category_iou"][category]
                corrupted = json.loads((base / f"{family}_4.json").read_text(encoding="utf-8"))["per_category_iou"][category]
                drops.append(100 * (float(clean) - float(corrupted)))
            family_drops[family] = float(np.mean(drops))
        worst_family = max(family_drops, key=family_drops.get)
        result[category] = {
            "condition": f"{worst_family}_4",
            "mean_category_degradation_pp": family_drops[worst_family],
            "available_saved_conditions": family_drops,
        }
    return result


def load_robustness_summary():
    """Model-level mean retention and minimum corrupted instance mIoU."""
    conditions = load_condition_metrics()
    summary = {}
    for model, values in conditions.items():
        clean = values["clean"]["instance_mIoU"]
        corrupted = [(name, row["instance_mIoU"]) for name, row in values.items() if name != "clean"]
        mean_corrupted = float(np.mean([score for _, score in corrupted]))
        mean_retention = float(np.mean([100 * score / clean for _, score in corrupted]))
        worst_condition, worst_score = min(corrupted, key=lambda item: item[1])
        summary[model] = {
            "clean_mIoU_percent": 100 * clean,
            "mean_corrupted_mIoU_percent": 100 * mean_corrupted,
            "mean_condition_retention_percent": mean_retention,
            "worst_case_mIoU_percent": 100 * worst_score,
            "worst_case_condition": worst_condition,
        }
    return summary


def load_npz(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def run_dir(model):
    return RESULTS / RUNS[model]


def load_matched_test_object(category, filename):
    """Read one ShapeNetPart test object and ensure inputs/targets match by arm."""
    samples = {model: load_npz(run_dir(model) / "test_predictions" / filename) for model in MODELS}
    reference = samples["Baseline"]
    for model, sample in samples.items():
        if not np.array_equal(sample["xyz"], reference["xyz"]):
            raise ValueError(f"Test geometry mismatch for {category} in {model}")
        if not np.array_equal(sample["target"], reference["target"]):
            raise ValueError(f"Test labels mismatch for {category} in {model}")
        if str(sample["category"].item()) != category:
            raise ValueError(f"Expected {category} in {filename}, found {sample['category'].item()}")
    return samples


def load_matched_corruption(category, condition):
    """Read saved corruption exports; require the same points, labels, and H5 row."""
    samples = {
        model: load_npz(run_dir(model) / "shapenet_c" / "predictions" / condition / f"{category}.npz")
        for model in MODELS
    }
    reference = samples["Baseline"]
    for model, sample in samples.items():
        for field in ("xyz", "target", "semantic_mask", "h5_row"):
            if not np.array_equal(sample[field], reference[field]):
                raise ValueError(f"Matched {field} mismatch for {category}/{condition} in {model}")
        if str(sample["category"].item()) != category:
            raise ValueError(f"Expected {category} sample, found {sample['category'].item()}")
    return samples
