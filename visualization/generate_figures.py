"""Rebuild the requested PointNet research figures from saved result files."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm

from data_loader import (load_category_corruption_degradation,
                         load_category_sensitivity,
                         load_category_worst_saved_conditions,
                         load_condition_metrics, load_matched_corruption,
                         load_matched_test_object, load_npz, load_robustness_summary,
                         run_dir)
from style_config import (CATEGORIES, CORRUPTION_COLORS, CORRUPTIONS, ERROR_COLOR,
                          INPUT_COLOR, MODELS, OUT, PARTS, PART_COLORS,
                          SAMPLE_FILES, UNSCORED_COLOR)


FIGURE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#697782", "axes.linewidth": .65,
    "xtick.color": "#35434E", "ytick.color": "#35434E",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 320,
}
plt.rcParams.update(FIGURE_STYLE)

# Unique, high-contrast colors for parts in the four selected categories.
# Unlike the broader dataset palette, no two IDs in this comparison share a color.
COMPARISON_PART_COLORS = {
    0: "#0072B2", 1: "#E69F00", 2: "#009E73", 3: "#CC79A7",
    8: "#D55E00", 9: "#56B4E9", 10: "#F0E442", 11: "#332288",
    30: "#882255", 31: "#44AA99", 32: "#AA4499", 33: "#117733",
    34: "#CC6677", 35: "#88CCEE", 44: "#661100", 45: "#6699CC",
    46: "#AA4466",
}


def load_cameras():
    path = Path(__file__).with_name("camera_views.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = {"Airplane", "Car", "Guitar", "Rocket", "Motorbike", "Skateboard"}
    if set(config["objects"]) != expected:
        raise ValueError(f"Camera config must define exactly {sorted(expected)}")
    return config["objects"]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", dpi=320)
    plt.close(fig)


def draw_3d(ax, xyz, labels=None, color=INPUT_COLOR, camera=None, size=3.0):
    camera = camera or {}
    if labels is None:
        ax.scatter(*xyz.T, c=color, s=size, depthshade=False, linewidths=0, rasterized=True)
    else:
        point_colors = [PART_COLORS[int(label)] if int(label) in PART_COLORS else UNSCORED_COLOR
                        for label in labels]
        ax.scatter(*xyz.T, c=point_colors, s=size, depthshade=False, linewidths=0, rasterized=True)
    ax.set_proj_type(camera.get("projection", "ortho"))
    ax.view_init(elev=camera["elevation"], azim=camera["azimuth"], roll=camera.get("roll", 0))
    limits = camera["axis_limits"]
    ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1]); ax.set_zlim(*limits[2])
    ax.set_box_aspect(camera["aspect_ratio"])
    ax.set_axis_off()


def semantic_legend(category):
    return [Patch(facecolor=PART_COLORS[p], edgecolor="none", label=f"Part {p}")
            for p in PARTS[category]]


def plot_dataset_overview_2d(samples):
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.0), constrained_layout=True)
    for col, category in enumerate(("Airplane", "Car", "Guitar", "Rocket")):
        sample = samples[category]
        a, b = load_cameras()[category]["projection_2d_axes"]
        for row, (key, title) in enumerate((("input", "Input"), ("parts", "Ground truth"))):
            ax = axes[row, col]
            if row == 0:
                ax.scatter(sample["xyz"][:, a], sample["xyz"][:, b], c=INPUT_COLOR,
                           s=2.0, linewidths=0, rasterized=True)
            else:
                colors = [PART_COLORS[int(label)] for label in sample["target"]]
                ax.scatter(sample["xyz"][:, a], sample["xyz"][:, b], c=colors,
                           s=2.0, linewidths=0, rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row == 0: ax.set_title(category, pad=8, fontweight="medium")
            if col == 0: ax.set_ylabel(title, rotation=0, labelpad=40, va="center")
    save(fig, "dataset_overview_2d.png")


def plot_dataset_overview_3d(samples, cameras):
    fig = plt.figure(figsize=(10.4, 5.2))
    grid = fig.add_gridspec(2, 4, left=.035, right=.99, top=.91, bottom=.13,
                            wspace=.025, hspace=.03)
    for col, category in enumerate(("Airplane", "Car", "Guitar", "Rocket")):
        sample = samples[category]
        for row in range(2):
            ax = fig.add_subplot(grid[row, col], projection="3d")
            draw_3d(ax, sample["xyz"], sample["target"] if row else None,
                    camera=cameras[category], size=2.2)
            if row == 0: ax.set_title(category, pad=-3, fontweight="medium")
            if col == 0:
                ax.text2D(-.05, .5, "Ground truth" if row else "Input", transform=ax.transAxes,
                          rotation=90, va="center", ha="right", fontsize=9, color="#35434E")
    save(fig, "dataset_overview_3d.png")


def plot_severity_curves(metrics):
    # Derive a shared vertical range from all measured degradations.
    vals = [metrics[m][f"{family}_{level}"]["degradation_pp"]
            for m in MODELS for family in CORRUPTIONS for level in range(5)]
    low, high = min(vals), max(vals)
    pad = max(1.0, (high - low) * .07)
    ymin, ymax = min(0.0, low) - pad, high + pad
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), sharex=True, sharey=True)
    x = np.arange(1, 6)
    for ax, model in zip(axes.flat, MODELS):
        for family in CORRUPTIONS:
            y = [metrics[model][f"{family}_{level}"]["degradation_pp"] for level in range(5)]
            ax.plot(x, y, color=CORRUPTION_COLORS[family], marker="o", markersize=3.2,
                    linewidth=1.45 if family == "add_global" else .95,
                    zorder=3 if family == "add_global" else 2)
        ax.axhline(0, color="#929CA4", linewidth=.7, linestyle=(0, (3, 3)), zorder=1)
        ax.set_title(model, loc="left", pad=5, fontweight="medium")
        ax.set_xlim(.8, 5.2); ax.set_ylim(ymin, ymax)
        ax.set_xticks(x); ax.tick_params(length=0, pad=4)
        ax.grid(axis="y", color="#E6EAED", linewidth=.55)
    for ax in axes[-1, :]: ax.set_xlabel("Corruption severity")
    for ax in axes[:, 0]: ax.set_ylabel("mIoU degradation (pp)")
    handles = [Line2D([0], [0], color=CORRUPTION_COLORS[f], marker="o", markersize=3.2,
                      linewidth=1.45 if f == "add_global" else .95, label=f)
               for f in CORRUPTIONS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .025), columnspacing=1.4, handlelength=1.8)
    fig.subplots_adjust(left=.09, right=.99, top=.97, bottom=.21, wspace=.06, hspace=.12)
    save(fig, "severity_degradation_curves_by_model.png")


def plot_category_heatmap(sensitivity):
    values = np.array([[sensitivity[model][cat] for cat in CATEGORIES] for model in MODELS])
    fig, ax = plt.subplots(figsize=(11.2, 3.4), constrained_layout=True)
    image = ax.imshow(values, aspect="auto", cmap="YlOrRd", interpolation="nearest",
                      vmin=0, vmax=max(1, float(values.max())))
    ax.set_yticks(range(len(MODELS)), MODELS)
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=35, ha="right")
    ax.tick_params(length=0, pad=5)
    ax.set_xlabel("ShapeNetPart category")
    ax.set_ylabel("Training model")
    cbar = fig.colorbar(image, ax=ax, fraction=.026, pad=.018)
    cbar.set_label("Mean mIoU degradation (pp)", labelpad=8)
    cbar.outline.set_linewidth(.5)
    save(fig, "category_sensitivity_heatmap.png")


def plot_category_corruption_heatmap(sensitivity):
    values = np.array([[sensitivity[family][category] for category in CATEGORIES]
                       for family in CORRUPTIONS])
    lower = min(0.0, float(values.min()))
    upper = max(0.01, float(values.max()))
    norm = TwoSlopeNorm(vmin=lower, vcenter=0, vmax=upper) if lower < 0 else None
    fig, ax = plt.subplots(figsize=(11.2, 4.2), constrained_layout=True)
    image = ax.imshow(values, aspect="auto", cmap="RdYlBu_r", norm=norm,
                      vmin=None if norm else 0, vmax=None if norm else upper,
                      interpolation="nearest")
    ax.set_yticks(range(len(CORRUPTIONS)), CORRUPTIONS)
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=35, ha="right")
    ax.tick_params(length=0, pad=5)
    ax.set_xlabel("ShapeNetPart category")
    ax.set_ylabel("Corruption family")
    cbar = fig.colorbar(image, ax=ax, fraction=.026, pad=.018)
    cbar.set_label("Mean mIoU degradation (pp)", labelpad=8)
    cbar.outline.set_linewidth(.5)
    save(fig, "category_sensitivity_corruption_heatmap.png")


AXIS_NAMES = ("x", "y", "z")


def projection_title(pair, category):
    plane = f"{AXIS_NAMES[pair[0]]}–{AXIS_NAMES[pair[1]]}"
    if category == "Airplane" and tuple(pair) == (0, 2):
        return "Overhead (x–z)"
    if category == "Motorbike" and tuple(pair) == (0, 1):
        return "Overhead (x–y)"
    return plane


def _2d_colors(sample, model=None):
    mask = sample["semantic_mask"].astype(bool)
    if model is None:
        return [PART_COLORS[int(part)] if valid else UNSCORED_COLOR
                for part, valid in zip(sample["target"], mask)]
    correct = sample["prediction"] == sample["target"]
    return [PART_COLORS[int(part)] if valid and ok else ERROR_COLOR if valid else UNSCORED_COLOR
            for part, valid, ok in zip(sample["target"], mask, correct)]


def plot_failure_case(category, condition, samples, camera, filename):
    # Display the corrupted Motorbike from overhead (x-y), revealing both wheels.
    pair = camera["projection_2d_axes"]
    low, high = camera.get("projection_2d_limits", [-1.05, 1.05])
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 3.65))
    fig.subplots_adjust(left=.015, right=.995, top=.82, bottom=.2, wspace=.02)
    reference = samples["Baseline"]
    titles = ("Ground truth", *MODELS)
    for col, (ax, title) in enumerate(zip(axes, titles)):
        sample = reference if col == 0 else samples[MODELS[col - 1]]
        colors = _2d_colors(sample, None if col == 0 else MODELS[col - 1])
        ax.scatter(reference["xyz"][:, pair[0]], reference["xyz"][:, pair[1]],
                   c=colors, s=5.2, linewidths=0, rasterized=True)
        ax.set_xlim(low, high); ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(title, pad=5, fontsize=9, fontweight="medium")
    fig.suptitle(f"{category} · {condition} · severity 5 · {projection_title(pair, category)}",
                 y=.97, fontsize=11, fontweight="medium")
    parts = [p for p in PARTS[category] if np.any(reference["target"] == p)]
    handles = [Patch(facecolor=PART_COLORS[p], edgecolor="none", label=f"Part {p}") for p in parts]
    if np.any(~reference["semantic_mask"].astype(bool)):
        handles.append(Patch(facecolor=UNSCORED_COLOR, edgecolor="none", label="Added point (unscored)"))
    handles.append(Patch(facecolor=ERROR_COLOR, edgecolor="none", label="Incorrect point"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(.5, .025), columnspacing=1.25, handlelength=1.1, fontsize=8)
    save(fig, filename)


def plot_plane_corruption_grid():
    """Show only saved Airplane exports from one H5 row in a 2x3 grid."""
    category = "Airplane"
    base = run_dir("Baseline") / "shapenet_c" / "predictions"
    conditions = ["clean", "jitter_4", "dropout_global_4", "dropout_local_4", "add_global_4"]
    samples = {condition: load_npz(base / condition / f"{category}.npz") for condition in conditions}
    h5_rows = {int(sample["h5_row"].item()) for sample in samples.values()}
    if len(h5_rows) != 1:
        raise ValueError(f"Airplane corruption examples do not share one source row: {h5_rows}")
    pair = load_cameras()[category]["projection_2d_axes"]
    low, high = -1.05, 1.05
    labels = {
        "clean": "Clean", "jitter_4": "Jitter · severity 5",
        "dropout_global_4": "Global dropout · severity 5",
        "dropout_local_4": "Local dropout · severity 5",
        "add_global_4": "Global point addition · severity 5",
    }
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.8))
    fig.subplots_adjust(left=.04, right=.98, top=.9, bottom=.15, wspace=.08, hspace=.16)
    for ax, condition in zip(axes.flat, conditions):
        sample = samples[condition]
        ax.scatter(sample["xyz"][:, pair[0]], sample["xyz"][:, pair[1]],
                   c=_2d_colors(sample), s=4.2, linewidths=0, rasterized=True)
        ax.set_xlim(low, high); ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(labels[condition], fontsize=9, pad=4, fontweight="medium")
    unavailable = axes.flat[5]
    unavailable.set_axis_off()
    unavailable.text(.5, .58, "No saved point-cloud exports", ha="center", va="center",
                     fontsize=9, color="#35434E", transform=unavailable.transAxes)
    unavailable.text(.5, .43, "Scale · Rotation · Local addition", ha="center", va="center",
                     fontsize=8, color="#697782", transform=unavailable.transAxes)
    parts = [Patch(facecolor=PART_COLORS[p], edgecolor="none", label=f"Part {p}") for p in PARTS[category]]
    parts.append(Patch(facecolor=UNSCORED_COLOR, edgecolor="none", label="Added point (unscored)"))
    fig.legend(handles=parts, loc="lower center", ncol=len(parts), frameon=False,
               bbox_to_anchor=(.5, .025), fontsize=8, handlelength=1.1, columnspacing=1.0)
    fig.suptitle("Airplane · saved corruption exports · overhead projection (x–z)",
                 y=.97, fontsize=11, fontweight="medium")
    save(fig, "airplane_corruption_examples.png")


def plot_selected_corruption_examples():
    """Compare clean points with requested/closest saved corruption exports."""
    selected = [
        ("Car", "jitter_4", "Jitter · severity 5", (0, 2)),
        ("Airplane", "add_global_4", "Global point addition · severity 5", (0, 2)),
        ("Motorbike", "dropout_local_4", "Local dropout · severity 5", (0, 1)),
        ("Skateboard", "jitter_4", "Jitter · severity 5", (0, 2)),
    ]
    base = run_dir("Baseline") / "shapenet_c" / "predictions"
    samples = {}
    for category, condition, _, _ in selected:
        clean = load_npz(base / "clean" / f"{category}.npz")
        corrupted = load_npz(base / condition / f"{category}.npz")
        clean_row, corrupted_row = int(clean["h5_row"].item()), int(corrupted["h5_row"].item())
        if clean_row != corrupted_row:
            raise ValueError(f"{category} clean/corrupt samples differ: {clean_row} vs {corrupted_row}")
        samples[category] = (clean, corrupted)

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.3))
    fig.subplots_adjust(left=.035, right=.99, top=.87, bottom=.22, wspace=.03, hspace=.13)
    for col, (category, condition, condition_label, pair) in enumerate(selected):
        clean, corrupted = samples[category]
        for row, sample in enumerate((clean, corrupted)):
            ax = axes[row, col]
            ax.scatter(sample["xyz"][:, pair[0]], sample["xyz"][:, pair[1]],
                       c=_2d_colors(sample), s=4.0, linewidths=0, rasterized=True)
            low, high = (-1.25, 1.25) if category == "Motorbike" else (-1.05, 1.05)
            ax.set_xlim(low, high); ax.set_ylim(low, high)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row == 0:
                ax.set_title(f"{category}\n{condition_label}", fontsize=9, pad=5, fontweight="medium")
        axes[0, col].text(-.05, .5, "Clean", transform=axes[0, col].transAxes,
                          rotation=90, ha="right", va="center", fontsize=8, color="#52606D")
        axes[1, col].text(-.05, .5, "Corrupted", transform=axes[1, col].transAxes,
                          rotation=90, ha="right", va="center", fontsize=8, color="#52606D")
        handles = [Patch(facecolor=PART_COLORS[p], edgecolor="none", label=f"Part {p}")
                   for p in PARTS[category]]
        if np.any(~corrupted["semantic_mask"].astype(bool)):
            handles.append(Patch(facecolor=UNSCORED_COLOR, edgecolor="none",
                                 label="Added (unscored)"))
        axes[1, col].legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.035),
                            ncol=min(4, len(handles)), frameon=False, fontsize=7,
                            handlelength=.9, columnspacing=.8, handletextpad=.35)
    fig.text(.5, .035,
             "Each column is one object category; Part IDs are its semantic segments, not separate object categories.",
             ha="center", va="center", fontsize=8, color="#52606D")
    fig.suptitle("Saved corruption examples · clean vs corrupted · GT semantic parts",
                 y=.97, fontsize=11, fontweight="medium")
    save(fig, "selected_corruption_examples.png")


def plot_worst_category_examples(category, condition, samples, camera, filename):
    pair_a = camera["projection_2d_axes"]
    other_pairs = camera.get("additional_2d_views", [])
    pairs = [pair_a] + other_pairs[:1]
    low, high = camera.get("projection_2d_limits", [-1.05, 1.05])
    fig, axes = plt.subplots(2, 5, figsize=(12.8, 6.0))
    fig.subplots_adjust(left=.035, right=.995, top=.88, bottom=.17, wspace=.02, hspace=.1)
    reference = samples["Baseline"]
    # Reuse the evaluation's saved per-shape IoU and verify it against the NPZ labels.
    instance_ious = {}
    h5_row = int(reference["h5_row"].item())
    for model in MODELS:
        source = run_dir(model) / "shapenet_c" / f"{condition}.json"
        evaluation = json.loads(source.read_text(encoding="utf-8"))
        matches = [row for row in evaluation["per_shape"]
                   if int(row["h5_row"]) == h5_row and row["category"] == category]
        if len(matches) != 1:
            raise ValueError(f"Expected one saved per-shape IoU for {model}/{category}/{condition}/row{h5_row}; got {len(matches)}")
        sample = samples[model]
        scored = sample["semantic_mask"].astype(bool)
        target = sample["target"][scored]
        prediction = sample["prediction"][scored]
        intersections = np.bincount(target[prediction == target], minlength=50)
        unions = (np.bincount(prediction, minlength=50) + np.bincount(target, minlength=50)
                  - intersections)
        parts = np.asarray(PARTS[category])
        computed_iou = float(np.divide(intersections[parts], unions[parts],
                                       out=np.ones(len(parts)), where=unions[parts] > 0).mean())
        saved_iou = float(matches[0]["iou"])
        if not np.isclose(computed_iou, saved_iou, atol=1e-7):
            raise ValueError(f"Saved/computed IoU mismatch for {model}/{category}/{condition}: {saved_iou} vs {computed_iou}")
        instance_ious[model] = saved_iou
    for row, pair in enumerate(pairs):
        for col, title in enumerate(("Ground truth", *MODELS)):
            ax = axes[row, col]
            sample = reference if col == 0 else samples[MODELS[col - 1]]
            labels = sample["target"] if col == 0 else sample["prediction"]
            semantic = reference["semantic_mask"].astype(bool)
            invalid = set(np.unique(labels[semantic]).tolist()) - set(PARTS[category])
            if invalid:
                raise ValueError(f"Unexpected predicted part IDs for {category}/{condition}: {sorted(invalid)}")
            point_colors = [COMPARISON_PART_COLORS[int(label)] if valid else UNSCORED_COLOR
                            for label, valid in zip(labels, semantic)]
            ax.scatter(reference["xyz"][:, pair[0]], reference["xyz"][:, pair[1]],
                       c=point_colors,
                       s=3.8, linewidths=0, rasterized=True)
            ax.set_xlim(low, high); ax.set_ylim(low, high)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row == 0:
                if col > 0:
                    title = f"{title}\nIoU {100 * instance_ious[MODELS[col - 1]]:.1f}%"
                ax.set_title(title, fontsize=9, pad=5, fontweight="medium")
        axes[row, 0].text(-.04, .5, projection_title(pair, category), transform=axes[row, 0].transAxes,
                          rotation=90, ha="right", va="center", fontsize=8, color="#52606D")
    parts = [Patch(facecolor=COMPARISON_PART_COLORS[p], edgecolor="none", label=f"Part {p}")
             for p in PARTS[category] if np.any(reference["target"] == p)]
    if np.any(~reference["semantic_mask"].astype(bool)):
        parts.append(Patch(facecolor=UNSCORED_COLOR, edgecolor="none", label="Added point (unscored)"))
    fig.legend(handles=parts, loc="lower center", ncol=len(parts), frameon=False,
               bbox_to_anchor=(.5, .025), fontsize=8, handlelength=1.1, columnspacing=1.1)
    fig.suptitle(f"{category} · {condition} · severity 5 · per-shape instance mIoU",
                 y=.97, fontsize=11, fontweight="medium")
    save(fig, filename)


def write_robustness_metrics(summary):
    path = Path(__file__).with_name("robustness_metrics.csv")
    fields = ["model", "clean_mIoU_percent", "mean_corrupted_mIoU_percent",
              "mean_condition_retention_percent", "worst_case_mIoU_percent", "worst_case_condition"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for model in MODELS:
            writer.writerow({"model": model, **summary[model]})
    return path


def write_report(summary, worst):
    lines = [
        "# PointNet Robustness Visualization Update", "",
        "Figures and metrics were regenerated from saved CSV, JSON, and NPZ evaluation artifacts only. No training, inference, or source-result edits were performed.", "",
        "## New figures", "",
        "- `figures/category_sensitivity_corruption_heatmap.png` — rows are the seven corruption families; columns are the 16 categories. Each cell averages clean-relative category mIoU degradation over severities 1–5 and four models.",
        "- `figures/airplane_corruption_examples.png` — 2 × 3 overhead projection of one Airplane source object with all saved corruption point-cloud exports.",
        "- `figures/selected_corruption_examples.png` — clean/corrupted GT comparison for Car, Airplane, Motorbike, and Skateboard. It uses the closest available saved conditions where requested NPZ exports are absent.",
        "- `figures/failure_case_add_global_motorbike.png` — Motorbike `add_global_4` comparison in an enlarged x–y overhead projection.",
        "- `figures/worst_corruption_airplane.png`, `figures/worst_corruption_car.png`, `figures/worst_corruption_motorbike.png`, `figures/worst_corruption_skateboard.png` — GT and all four model part predictions for the selected severity-5 corruptions, using unique part colors.",
        "", "## Figure captions", "",
        "**Category × corruption heatmap.** Redder cells indicate larger average clean-relative category mIoU loss; `add_global` is the most damaging family overall, while a few negative cells indicate improved category mIoU under that condition average.",
        "**Airplane corruption panel.** A shared overhead x–z view makes the geometry changes directly comparable. Only saved point-cloud exports are shown; the final cell lists unavailable exports.",
        "**Selected corruption examples.** Each column compares one clean object and its matched corrupted export. Car scale, Motorbike local point addition, and Skateboard rotation exports are missing; the figure uses Car jitter, Motorbike local dropout, and Skateboard jitter, respectively. Airplane uses the requested global point addition.",
        "**Model prediction panels.** Ground truth and all four model predictions share the same corrupted sample and two projections. Each semantic part has a unique color across the four figures; grey marks unscored inserted points. Predictions are colored by predicted part, not by correctness.",
        "**IoU values.** Each model panel reports the saved per-shape instance mIoU for that exact object and corruption, shown as a percentage. Scores are recomputed from the exported predictions and checked against the evaluation JSON; unscored added points are excluded, and absent parts follow the evaluation rule (IoU = 1 when absent from both target and prediction).",
        "**Part labels.** A point cloud belongs to one ShapeNetPart object category at a time (for example, Airplane). The colored `Part 0`–`Part 3` labels are that category's semantic segments (such as body, wings, and tail), not four different object categories. ShapeNetPart uses global part IDs, so each object category has its own fixed subset of IDs.",
        "", "## Robustness metrics", "",
        "Retention is the arithmetic mean of the 35 per-condition ratios `corrupted instance mIoU / clean instance mIoU × 100%`. Worst-case robustness is the minimum instance mIoU among the 35 corrupted conditions; the condition is shown for traceability.", "",
        "| Model | Clean mIoU | Mean corrupted mIoU | Mean retention | Worst-case mIoU | Worst condition |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for model in MODELS:
        row = summary[model]
        lines.append(f"| {model} | {row['clean_mIoU_percent']:.2f}% | {row['mean_corrupted_mIoU_percent']:.2f}% | {row['mean_condition_retention_percent']:.2f}% | {row['worst_case_mIoU_percent']:.2f}% | `{row['worst_case_condition']}` |")
    lines += ["", "Machine-readable values: `robustness_metrics.csv`.", "",
              "## Sample selection and limits", "",
              "Selected severity-5 model panels: Airplane `add_global_4`, Car `add_global_4`, Motorbike `add_global_4`, and Skateboard `jitter_4`. `add_global_4` had the largest average category IoU drop across models among the saved visual exports for Airplane, Car, and Motorbike.",
              "Requested Car scale and Motorbike local point addition exports are absent, so the panels use the most damaging available exported corruption (`add_global_4`). Skateboard rotation is absent; as requested, the panel uses `jitter_4`.",
              "The Airplane panel uses the same source row for clean, jitter, global dropout, local dropout, and global point addition. Scale, rotation, and local point addition point-cloud exports are absent; those conditions are identified in the final grid cell rather than reconstructed.",
              "The prior Motorbike figure showed a foreshortened side projection. The saved sample contains 2,048 scored semantic points and 100 unscored inserted points; the x–y overhead projection reveals both wheels and the full object. The source points were not truncated.",
              "Rotation metrics remain present in the severity figures, but no rotation-corrupted point-cloud NPZ exists to visually inspect. Camera settings alter only display projection and never rotate XYZ data.", ""]
    Path(__file__).with_name("REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cameras = load_cameras()
    test_samples = {
        category: load_matched_test_object(category, SAMPLE_FILES[category])
        for category in ("Airplane", "Car", "Guitar", "Rocket")
    }
    reference_samples = {category: samples["Baseline"] for category, samples in test_samples.items()}
    metrics = load_condition_metrics()
    sensitivity = load_category_sensitivity()
    family_sensitivity = load_category_corruption_degradation()
    summary = load_robustness_summary()
    worst = load_category_worst_saved_conditions()

    plot_dataset_overview_2d(reference_samples)
    plot_dataset_overview_3d(reference_samples, cameras)
    plot_severity_curves(metrics)
    plot_category_heatmap(sensitivity)
    plot_category_corruption_heatmap(family_sensitivity)
    plot_plane_corruption_grid()
    plot_selected_corruption_examples()

    motorbike = load_matched_corruption("Motorbike", "add_global_4")
    guitar = load_matched_corruption("Guitar", "dropout_local_4")
    plot_failure_case("Motorbike", "add_global_4", motorbike, cameras["Motorbike"],
                      "failure_case_add_global_motorbike.png")
    plot_failure_case("Guitar", "dropout_local_4", guitar, cameras["Guitar"],
                      "failure_case_dropout_local_guitar.png")
    selected_panel_conditions = {
        "Airplane": "add_global_4", "Car": "add_global_4",
        "Motorbike": "add_global_4", "Skateboard": "jitter_4",
    }
    for category, condition in selected_panel_conditions.items():
        samples = load_matched_corruption(category, condition)
        plot_worst_category_examples(category, condition, samples, cameras[category],
                                     f"worst_corruption_{category.lower()}.png")
    write_robustness_metrics(summary)
    write_report(summary, worst)
    print(json.dumps({"figures": sorted(path.name for path in OUT.glob("*.png")),
                      "figure_count": len(list(OUT.glob("*.png"))),
                      "worst_saved_conditions": {k: v["condition"] for k, v in worst.items()},
                      "metrics_file": "visualization/robustness_metrics.csv"}, indent=2))


if __name__ == "__main__":
    main()
