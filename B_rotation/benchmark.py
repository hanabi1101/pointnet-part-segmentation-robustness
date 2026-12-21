"""Time prediction on clean shapes with inputs resident on the GPU."""
import argparse
import csv
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from evaluate import MaskPools, rotations


@torch.inference_mode()
def infer(model, xyz, labels, valid, sor, vote):
    mask = None
    if sor:
        distances = torch.cdist(xyz, xyz, compute_mode='donot_use_mm_for_euclid_dist')
        local = distances.topk(9, largest=False).values[:, :, 1:].mean(-1)
        del distances
        mask = local > local.mean(1, True) + local.std(1, correction=0, keepdim=True)
    total = 0
    for i, matrix in enumerate(rotations(15, xyz.device)):
        view = xyz if i == 0 else xyz @ matrix.T
        if sor:
            with MaskPools(mask):
                scores = model(view.transpose(1, 2), labels)[0]
        else:
            scores = model(view.transpose(1, 2), labels)[0]
        scores = scores.masked_fill(~valid[:, None], -torch.inf)
        if not vote:
            return scores.argmax(-1).cpu()
        prob = scores.softmax(-1)
        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1).mean(-1)
        total = total + (-entropy / .1).exp()[:, None, None] * prob
    return total.argmax(-1).cpu()


def benchmark(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from shapenet_c_eval import get_model, CATEGORIES, PARTS
    device = torch.device('cuda')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = get_model(50, normal_channel=False).to(device).eval()
    model.load_state_dict(state['model'])
    with h5py.File(args.data/'clean.h5') as f:
        xyz = torch.tensor(f['data'][:336], dtype=torch.float32, device=device)
        cat = torch.tensor(f['label'][:336].reshape(-1), dtype=torch.long, device=device)
    onehot = torch.nn.functional.one_hot(cat,16).float()
    allowed = torch.zeros((16,50), dtype=torch.bool, device=device)
    for j, name in enumerate(CATEGORIES):
        allowed[j, PARTS[name]] = True
    valid = allowed[cat]
    modes = [('original',False,False), ('sor',True,False),
             ('weighted',False,True), ('sor_weighted',True,True)]
    with args.out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['batch','method','ms_per_shape','gpu'])
        for batch in range(21):
            sl = slice(16*batch,16*batch+16)
            x, y, v = xyz[sl], onehot[sl], valid[sl]
            k = batch % 4
            for method,sor,vote in modes[k:]+modes[:k]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                infer(model,x,y,v,sor,vote)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                if batch:
                    writer.writerow([batch,method,elapsed*1000/16,torch.cuda.get_device_name()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('repo','data','checkpoint','out'):
        parser.add_argument('--'+name, type=Path,required=True)
    benchmark(parser.parse_args())
