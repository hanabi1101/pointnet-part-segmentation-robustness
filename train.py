"""PointNet part segmentation baseline with validation-only model selection."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from augmentation import augment
from dataset import DEFAULT_ROOT, ShapeNetPart

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "models"))
from pointnet_part_seg import get_loss, get_model


def shape_iou(prediction, target, parts):
    intersection = np.bincount(target[prediction == target], minlength=50)
    union = np.bincount(prediction, minlength=50) + np.bincount(target, minlength=50) - intersection
    selected = np.asarray(parts)
    return float(np.divide(intersection[selected], union[selected], out=np.ones(len(selected)), where=union[selected] > 0).mean())


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process. Run from a native Mac terminal or GPU-enabled execution environment.")
    return torch.device(name)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def make_loader(dataset, batch, shuffle=False, generator=None):
    # One process keeps NumPy sampling state resumable and avoids duplicated caches.
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=0,
                      drop_last=shuffle and len(dataset) % batch == 1, generator=generator)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def evaluate(model, dataset, batch, device, export=None):
    model.eval()
    per_category = {name: [] for name in dataset.categories}
    correct, count = 0, 0
    records = []
    for xyz, category, target, indices in make_loader(dataset, batch):
        onehot = F.one_hot(category.to(device), num_classes=16).float()
        predictions, _ = model(xyz.to(device).transpose(1, 2), onehot)
        scores = predictions.cpu().numpy()
        truth = target.numpy()
        for row, (cat, index) in enumerate(zip(category.tolist(), indices.tolist())):
            parts = np.asarray(dataset.parts[cat])
            predicted = parts[scores[row][:, parts].argmax(axis=1)]
            iou = shape_iou(predicted, truth[row], parts)
            name = dataset.categories[cat]
            per_category[name].append(iou)
            correct += int((predicted == truth[row]).sum())
            count += len(predicted)
            records.append({"file": dataset.files[index], "category": name, "iou": iou})
            if export is not None and len(per_category[name]) <= 2:
                np.savez_compressed(export / f"{name}_{len(per_category[name]):02d}.npz",
                                    xyz=xyz[row].numpy(), target=truth[row], prediction=predicted,
                                    category=name, source_file=dataset.files[index])
    observed = {key: float(np.mean(value)) for key, value in per_category.items() if value}
    return {"split": dataset.split, "shapes": len(dataset), "points_per_shape": dataset.npoints,
            "point_accuracy": correct / count,
            "instance_mIoU": float(np.mean([row["iou"] for row in records])),
            "class_mIoU": float(np.mean(list(observed.values()))),
            "per_category_iou": observed, "per_shape": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--run", type=Path, default=PROJECT / "runs/baseline_seed42")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--augmentation", choices=["baseline", "noise", "dropout", "both"], default="baseline")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--evaluate", choices=["val", "test"])
    args = parser.parse_args()
    if args.batch_size < 2 or args.points < 1:
        parser.error("Training batch size must be at least 2 and points must be positive")
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = get_model(part_num=50, normal_channel=False).to(device)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.xavier_normal_(module.weight)
            torch.nn.init.zeros_(module.bias)
    criterion = get_loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    args.run.mkdir(parents=True, exist_ok=True)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"backend": str(device), "torch": str(torch.__version__), "model": "pointnet_part_seg",
                   "source_sha256": {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
                                     for name in ["train.py", "dataset.py", "augmentation.py", "splits.json",
                                                  "models/pointnet_part_seg.py", "models/pointnet_utils.py"]},
                   "MPS_CPU_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
                   "input": "XYZ and known 16-way object category; no normals",
                   "loss": "NLL + 0.001 feature-transform regularizer",
                   "initialization": "upstream Linear Xavier-normal/zero-bias; default Conv1d initialization",
                   "baseline_augmentation": "isotropic scale [0.8,1.25], translation per-axis [-0.1,0.1]",
                   "learning_rate_schedule": "0.5 decay every 20 epochs, minimum 0.00001",
                   "sampling": "random with replacement; fixed per-shape validation/test seed",
                   "checkpoint_selection": "maximum validation instance_mIoU; test excluded",
                   "training_budget_note": "30-epoch initial course-project budget, not a claim to reproduce upstream 251-epoch scores"})
    config_path = args.run / "config.json"
    if args.evaluate:
        checkpoint = torch.load(args.run / "best.pth", map_location="cpu", weights_only=True)
        recorded = checkpoint["config"]
        if args.points != recorded["points"]:
            raise ValueError(f"Use the checkpoint's point count: --points {recorded['points']}")
        model.load_state_dict(checkpoint["model"])
        dataset = ShapeNetPart(args.evaluate, args.points, recorded["seed"], args.data)
        export = args.run / f"{args.evaluate}_predictions"
        export.mkdir(exist_ok=True)
        result = evaluate(model, dataset, args.batch_size, device, export)
        result.update({"checkpoint_epoch": checkpoint["epoch"], "checkpoint": "best.pth",
                       "known_object_category_used": True, "not_used_for_checkpoint_selection": args.evaluate == "test"})
        (args.run / f"{args.evaluate}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "per_shape"}), flush=True)
        return
    start_epoch, best = 0, -1.0
    if config_path.exists():
        if not args.resume:
            raise FileExistsError(f"Run already initialized: {args.run}; use --resume or another directory")
        previous = json.loads(config_path.read_text())
        for key in ("points", "batch_size", "seed", "augmentation", "learning_rate", "limit_train", "limit_val", "data"):
            if previous[key] != config[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        checkpoint = torch.load(args.run / "last.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, best = checkpoint["epoch"], checkpoint["best_validation_mIoU"]
        np.random.set_state(("MT19937", checkpoint["numpy_rng_keys"].numpy().astype(np.uint32), *checkpoint["numpy_rng_tail"]))
        torch.set_rng_state(checkpoint["torch_rng"])
        generator.set_state(checkpoint["loader_rng"])
        rng.bit_generator.state = checkpoint["augmentation_rng"]
        if device.type == "mps" and "mps_rng" in checkpoint:
            torch.mps.set_rng_state(checkpoint["mps_rng"])
    elif args.resume:
        raise FileNotFoundError("No existing run to resume")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    train = ShapeNetPart("train", args.points, args.seed, args.data, args.limit_train)
    val = ShapeNetPart("val", args.points, args.seed, args.data, args.limit_val)
    loader = make_loader(train, args.batch_size, True, generator)
    (args.run / "process.json").write_text(json.dumps({"pid": os.getpid(), "status": "running", "target_epochs": args.epochs}, indent=2) + "\n")
    print(json.dumps({"status": "started", "device": str(device), "train_shapes": len(train),
                      "val_shapes": len(val), "epochs": args.epochs, "resumed_after_epoch": start_epoch,
                      "points": args.points, "batch_size": args.batch_size}), flush=True)
    history = args.run / "history.csv"
    fields = ["epoch", "learning_rate", "train_loss", "val_point_accuracy", "val_instance_mIoU", "val_class_mIoU", "train_seconds", "validation_seconds", "epoch_seconds"]
    with history.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if handle.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            start = time.perf_counter()
            learning_rate = max(args.learning_rate * 0.5**(epoch // 20), 0.00001)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            momentum = max(0.1 * 0.5**(epoch // 20), 0.01)
            for module in model.modules():
                if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    module.momentum = momentum
            model.train()
            total_loss, shapes = 0.0, 0
            for step, (xyz, category, target, _) in enumerate(loader, start=1):
                array, labels = xyz.numpy().copy(), target.numpy().copy()
                array *= rng.uniform(0.8, 1.25, (len(array), 1, 1)).astype(np.float32)
                array += rng.uniform(-0.1, 0.1, (len(array), 1, 3)).astype(np.float32)
                array, labels = augment(array, labels, rng, args.augmentation)
                if array.shape != (len(xyz), args.points, 3) or labels.shape != target.shape:
                    raise ValueError("Augmentation must preserve batched point and label shapes")
                if not np.isfinite(array).all() or labels.dtype != np.int64:
                    raise ValueError("Invalid augmented coordinates or labels")
                xyz_device = torch.from_numpy(array).to(device).transpose(1, 2)
                target_device = torch.from_numpy(labels).to(device).reshape(-1)
                onehot = F.one_hot(category.to(device), num_classes=16).float()
                optimizer.zero_grad(set_to_none=True)
                predictions, transform = model(xyz_device, onehot)
                loss = criterion(predictions.reshape(-1, 50), target_device, transform)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xyz)
                shapes += len(xyz)
                if step % 100 == 0:
                    print(json.dumps({"epoch": epoch + 1, "batch": step, "total_batches": len(loader),
                                      "mean_loss": total_loss / shapes, "elapsed_seconds": round(time.perf_counter() - start, 1)}), flush=True)
            synchronize(device)
            trained = time.perf_counter()
            metrics = evaluate(model, val, args.batch_size, device)
            synchronize(device)
            finished = time.perf_counter()
            improved = metrics["instance_mIoU"] > best
            best = max(best, metrics["instance_mIoU"])
            state = np.random.get_state()
            payload = {"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "best_validation_mIoU": best, "validation_metrics": metrics, "config": config,
                       "numpy_rng_keys": torch.from_numpy(state[1].astype(np.int64)), "numpy_rng_tail": list(state[2:]),
                       "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(),
                       "augmentation_rng": rng.bit_generator.state}
            if device.type == "mps":
                payload["mps_rng"] = torch.mps.get_rng_state()
            save_checkpoint(args.run / "last.pth", payload)
            if improved:
                save_checkpoint(args.run / "best.pth", payload)
            row = dict(zip(fields, [epoch + 1, learning_rate, total_loss / shapes, metrics["point_accuracy"],
                                   metrics["instance_mIoU"], metrics["class_mIoU"], trained - start, finished - trained, finished - start]))
            writer.writerow(row)
            handle.flush()
            (args.run / "latest.json").write_text(json.dumps({**row, "best_validation_mIoU": best, "target_epochs": args.epochs}, indent=2) + "\n")
            print(json.dumps({"status": "epoch_complete", **row, "best_validation_mIoU": best}), flush=True)
    print(json.dumps({"status": "complete", "completed_epochs": args.epochs, "best_validation_mIoU": best}), flush=True)
    (args.run / "process.json").write_text(json.dumps({"pid": os.getpid(), "status": "complete", "completed_epochs": args.epochs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
