"""Run with the extracted ShapeNetPart root as argument."""
import sys
import numpy as np
from dataset import ShapeNetPart
from augmentation import augment, SIGMA

np.random.seed(42)
data = ShapeNetPart("train", 2048, 42, sys.argv[1])
first = {}
for i, path in enumerate(data.files):
    first.setdefault(path.split("/")[0], i)
assert len(first) == 16
samples = [data[i] for i in first.values()]
xyz = np.stack([sample[0] for sample in samples])
parts = np.stack([sample[2] for sample in samples])
ids = np.arange(16 * 2048).reshape(16, 2048).astype(np.int64)
original = xyz.copy()


def run(mode):
    rng = np.random.default_rng(42)
    state = rng.bit_generator.state
    x, y = augment(xyz, ids, rng, mode)
    assert rng.bit_generator.state == state
    assert x.shape == xyz.shape and x.dtype == np.float32
    assert y.shape == ids.shape and y.dtype == np.int64
    return x, y


clean, base_ids = run("baseline")
noise, noise_ids = run("noise")
drop, kept = run("dropout")
both, combined = run("both")
assert np.array_equal(clean, original) and np.array_equal(xyz, original)
assert np.array_equal(base_ids, ids) and np.array_equal(noise_ids, ids)
assert np.array_equal(kept, combined)
assert np.all(kept // 2048 == np.arange(16)[:, None])
counts = np.array([len(np.unique(row)) for row in kept])
assert counts.min() > 0 and counts.max() <= 2048 and counts.std() > 0
for row, count in zip(kept, counts):
    assert np.array_equal(row[:count], np.unique(row))
assert np.max(np.abs(noise - original)) <= 0.050001
assert np.isfinite(both).all()
for mode in ("noise", "dropout", "both"):
    assert all(np.array_equal(a,b) for a,b in zip(run(mode),run(mode)))
assert np.array_equal(drop, original.reshape(-1, 3)[kept])
assert np.array_equal(both, noise.reshape(-1, 3)[kept])
assert abs((noise - original).std() - SIGMA) < 0.0002
for mode in ("dropout", "both"):
    _, actual = augment(xyz, parts, np.random.default_rng(42), mode)
    assert np.array_equal(actual, parts.reshape(-1)[kept])

# Reproduce A's two uniform draws. Check for shifted reuse between batches.
rng = np.random.default_rng(42)
fields = []
for step in range(2):
    rng.uniform(0.8, 1.25, (16, 1, 1))
    rng.uniform(-0.1, 0.1, (16, 1, 3))
    field, _ = augment(np.zeros_like(xyz), parts, rng, "noise")
    fields.append(field.ravel())
assert np.intersect1d(*fields).size < fields[0].size * 0.02
print("PASS: real part labels and consecutive batch noise")
print("PASS: 16 categories, aligned labels, paired interventions, fixed shapes")
