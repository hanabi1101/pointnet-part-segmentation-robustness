"""Evaluate frozen PointNet on matched native ShapeNet-C inputs."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.overrides import TorchFunctionMode


class MaskPools(TorchFunctionMode):
    """Exclude isolated points only during the three max reductions."""
    def __init__(self, mask):
        self.mask = mask
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.max and len(args) == 2 and args[1] == 2:
            self.calls += 1
            args = (args[0].masked_fill(self.mask[:, None], -torch.inf), 2)
        return func(*args, **(kwargs or {}))


def rotations(angle, device):
    yield torch.eye(3, device=device)
    for axis in range(3):
        for sign in (-1, 1):
            a = np.deg2rad(angle * sign)
            c, s = np.cos(a), np.sin(a)
            matrix = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            yield torch.tensor(np.roll(matrix, (axis, axis), (0, 1)),
                               device=device, dtype=torch.float32)


def predict(model, xyz, onehot, valid, mask, args):
    total = weighted = norm = 0
    for i, rotation in enumerate(rotations(args.angle, xyz.device)):
        view = xyz if i == 0 else xyz @ rotation.T
        if mask is None:
            scores = model(view.transpose(1, 2), onehot)[0]
        else:
            with MaskPools(mask) as pools:
                scores = model(view.transpose(1, 2), onehot)[0]
            assert pools.calls == 3
        prob = scores.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        if i == 0:
            original = prob.argmax(-1)
        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1).mean(-1)
        weight = (-entropy / args.temperature).exp()[:, None, None]
        weighted = weighted + weight * prob
        norm = norm + weight
        total = total + prob
    return torch.stack([original, total.argmax(-1), (weighted / norm).argmax(-1)])


@torch.inference_mode()
def run(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from shapenet_c_eval import CATEGORIES, PARTS, CONDITIONS, get_model, score_semantic_points
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = get_model(50, normal_channel=False).to(device).eval()
    model.load_state_dict(state['model'])
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(batch=args.batch, limit=args.limit, angle=args.angle, temperature=args.temperature,
                all=args.all, epoch=state['epoch'], device=str(device),
                sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    settings = args.out/'settings.json'
    if args.resume:
        previous = json.loads(settings.read_text())
        if any(previous[k] != v for k, v in meta.items() if k != 'all'):
            raise ValueError('Checkpoint or inference settings differ')
    print(meta, flush=True)
    (args.out/'settings.json').write_text(json.dumps(meta, default=str, indent=2))
    allowed = torch.zeros((16, 50), dtype=torch.bool, device=device)
    for j, name in enumerate(CATEGORIES):
        allowed[j, PARTS[name]] = True
    for condition in (CONDITIONS if args.all else ['clean', 'rotate_4', 'rotate_0', 'rotate_1', 'rotate_2', 'rotate_3']):
        existing = args.out/(condition+'.csv')
        if args.resume and existing.exists():
            with existing.open() as source:
                records = list(csv.DictReader(source))
            if [int(r['row']) for r in records] != list(range(2874)):
                raise ValueError(f'Incomplete file: {existing}')
            continue
        # Different native point counts can leave large cached CUDA blocks between files.
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        start = time.perf_counter()
        with h5py.File(args.data/(condition+'.h5')) as h:
            ids = np.arange(len(h['data']))
            if args.limit:
                ids = np.sort(np.random.default_rng(42).choice(ids, args.limit, replace=False))
            points = h['data'][:].astype('float32')[ids]
            labels = h['label'][:].reshape(-1).astype('int64')[ids]
            target = h['pid'][:][ids]
        rows = []
        for offset in range(0, len(ids), args.batch):
            sl = slice(offset, offset+args.batch)
            xyz = torch.from_numpy(points[sl]).to(device)
            cat = torch.from_numpy(labels[sl]).to(device)
            onehot = torch.nn.functional.one_hot(cat, 16).float()
            dist = torch.cdist(xyz, xyz, compute_mode='donot_use_mm_for_euclid_dist')
            distances = dist.topk(9, largest=False).values[:, :, 1:].mean(-1)
            del dist
            mask = distances > distances.mean(1, True) + distances.std(1, correction=0, keepdim=True)
            preds = torch.cat([predict(model, xyz, onehot, allowed[cat], m, args)
                               for m in (None, mask)]).cpu().numpy()
            assert not mask.all(1).any()
            rates = mask.float().mean(1).cpu().numpy()
            for j, category in enumerate(labels[sl]):
                parts = np.asarray(PARTS[CATEGORIES[category]])
                values = [score_semantic_points(p, target[offset+j], parts)[0] for p in preds[:, j]]
                rows.append([ids[offset+j], CATEGORIES[category], rates[j], *values])
        path = args.out/(condition+'.csv')
        with path.with_suffix('.tmp').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['row','category','masked','original','mean','weighted','sor','sor_mean','sor_weighted'])
            writer.writerows(rows)
        path.with_suffix('.tmp').replace(path)
        print(condition, np.round(np.mean([r[2:] for r in rows], axis=0)*100, 3),
              round(time.perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'data', 'checkpoint', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--angle', type=float, default=15)
    parser.add_argument('--temperature', type=float, default=.1)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.resume and (not args.all or args.limit):
        parser.error('Resume requires --all and full samples')
    if args.temperature < .01 or args.batch < 1 or args.limit < 0:
        parser.error('Use temperature >= 0.01, batch >= 1 and limit >= 0.')
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        parser.error('Use a new output directory for each run.')
    run(args)
