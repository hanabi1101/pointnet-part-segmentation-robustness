"""ShapeNetPart XYZ loader, following the pinned upstream normalization protocol."""
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parent
DEFAULT_ROOT = PROJECT / "data/shapenetcore_partanno_segmentation_benchmark_v0_normal"
PARTS = {
    "Airplane": [0, 1, 2, 3], "Bag": [4, 5], "Cap": [6, 7],
    "Car": [8, 9, 10, 11], "Chair": [12, 13, 14, 15],
    "Earphone": [16, 17, 18], "Guitar": [19, 20, 21], "Knife": [22, 23],
    "Lamp": [24, 25, 26, 27], "Laptop": [28, 29],
    "Motorbike": [30, 31, 32, 33, 34, 35], "Mug": [36, 37],
    "Pistol": [38, 39, 40], "Rocket": [41, 42, 43],
    "Skateboard": [44, 45, 46], "Table": [47, 48, 49],
}


class ShapeNetPart(Dataset):
    def __init__(self, split, npoints=1024, seed=42, root=DEFAULT_ROOT, limit=0):
        self.root, self.split = Path(root), split
        self.npoints, self.seed = npoints, seed
        categories = dict(line.split() for line in (self.root / "synsetoffset2category.txt").read_text().splitlines() if line.strip())
        self.categories = list(categories)
        self.category_ids = {code: index for index, code in enumerate(categories.values())}
        self.parts = [PARTS[name] for name in self.categories]
        self.files = sorted(json.loads((PROJECT / "splits.json").read_text())[split])
        if limit:
            self.files = self.files[:limit]
        self.cache = {}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        name = self.files[index]
        category = self.category_ids[name.split("/")[0]]
        if index not in self.cache:
            raw = np.loadtxt(self.root / name, dtype=np.float32)
            xyz, labels = raw[:, :3].copy(), raw[:, -1].astype(np.int64)
            assert np.isfinite(xyz).all()
            assert np.isin(labels, self.parts[category]).all(), name
            xyz -= xyz.mean(axis=0)
            radius = np.linalg.norm(xyz, axis=1).max()
            assert radius > 0
            xyz /= radius
            # Cache normalized XYZ/labels only; augmentation always works on copies.
            self.cache[index] = xyz, labels
        xyz, labels = self.cache[index]
        if self.split == "train":
            choice = np.random.choice(len(labels), self.npoints, replace=True)
        else:
            choice = np.random.default_rng(self.seed + index).choice(len(labels), self.npoints, replace=True)
        return xyz[choice].copy(), category, labels[choice].copy(), index
