"""Role B: aligned, fixed-size training augmentations for A's PointNet."""
import numpy as np

SIGMA = 0.01
CLIP = 0.05
MAX_DROP = 0.20


def augment(points, labels, rng, mode="baseline"):
    """Called after A's scale and translation, once per training batch."""
    if mode not in ("baseline", "noise", "dropout", "both"):
        raise ValueError(f"Unknown mode: {mode}")
    if points.ndim != 3 or points.shape[2] != 3 or labels.shape != points.shape[:2]:
        raise ValueError("Expected XYZ [B,N,3] and part IDs [B,N]")
    if mode == "baseline":
        return points, labels

    # Read one seed from a distant stream, then spawn separate generators.
    # A advances its own state before every call and saves it for resume.
    seed = int(rng.bit_generator.jumped().random_raw())
    noise_seed, drop_seed = np.random.SeedSequence(seed).spawn(2)
    xyz = points.copy()
    parts = labels.copy()
    if mode in ("noise", "both"):
        noise_rng = np.random.default_rng(noise_seed)
        noise = noise_rng.normal(0, SIGMA, xyz.shape)
        xyz += np.clip(noise, -CLIP, CLIP).astype(xyz.dtype)

    if mode in ("dropout", "both"):
        drop_rng = np.random.default_rng(drop_seed)
        n = xyz.shape[1]
        for i in range(len(xyz)):
            probability = drop_rng.uniform(0, MAX_DROP)
            retained = np.flatnonzero(drop_rng.random(n) >= probability)
            if not retained.size:
                retained = drop_rng.integers(n, size=1)
            padding = drop_rng.choice(retained, n - retained.size, replace=True)
            indices = np.concatenate((retained, padding))
            xyz[i] = xyz[i, indices]
            parts[i] = parts[i, indices]
    return xyz, parts
