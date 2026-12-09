"""Course-project ShapeNet-C evaluation with native point counts and explicit masking."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'shapenet_c_preparation/vendor'))
import h5py

from dataset import PARTS
from train import choose_device, get_model, shape_iou, synchronize

CATEGORIES = list(PARTS)
CORRUPTIONS = ['jitter','dropout_global','dropout_local','add_global','add_local','scale','rotate']
CONDITIONS = ['clean'] + [f'{kind}_{level}' for kind in CORRUPTIONS for level in range(5)]
EXPORT_CONDITIONS = {'clean','jitter_4','dropout_global_4','dropout_local_4','add_global_4'}


def score_semantic_points(predicted, target, parts):
    """Marker-50 points affect inference but do not have ordinary semantic ground truth."""
    if not np.isin(target, list(parts)+[50]).all():
        raise ValueError('Unexpected target part ID for the known category')
    keep = target != 50
    if not keep.any():
        raise ValueError('No semantically labeled points in this shape')
    return (shape_iou(predicted[keep], target[keep], parts),
            int((predicted[keep] == target[keep]).sum()), int(keep.sum()), int((~keep).sum()))


@torch.inference_mode()
def evaluate_h5(model, path, device, batch_size=16, limit=0, export=None):
    model.eval()
    category_iou = {name: [] for name in CATEGORIES}
    records = []
    correct, scored, ignored = 0, 0, 0
    with h5py.File(path,'r') as handle:
        total, points, dimensions = handle['data'].shape
        assert dimensions == 3 and handle['pid'].shape == (total,points)
        count = min(total,limit) if limit else total
        for start in range(0,count,batch_size):
            stop = min(start+batch_size,count)
            xyz = np.asarray(handle['data'][start:stop],dtype=np.float32)
            categories = np.asarray(handle['label'][start:stop],dtype=np.int64).reshape(-1)
            target = np.asarray(handle['pid'][start:stop],dtype=np.int64)
            assert np.isfinite(xyz).all() and ((categories >= 0) & (categories < 16)).all()
            # No subsampling, padding, denoising or renormalization of official test arrays.
            onehot = F.one_hot(torch.from_numpy(categories).to(device),num_classes=16).float()
            scores,_ = model(torch.from_numpy(xyz).to(device).transpose(1,2),onehot)
            scores = scores.cpu().numpy()
            assert scores.shape == (stop-start,points,50) and np.isfinite(scores).all()
            for row,category_id in enumerate(categories):
                name = CATEGORIES[int(category_id)]
                parts = np.asarray(PARTS[name])
                predicted = parts[scores[row][:,parts].argmax(axis=1)]
                iou,hits,nvalid,nspecial = score_semantic_points(predicted,target[row],parts)
                correct += hits
                scored += nvalid
                ignored += nspecial
                category_iou[name].append(iou)
                records.append({'h5_row':start+row,'category':name,'iou':iou,
                                'semantic_points':nvalid,'marker_50_points':nspecial})
                if export is not None and len(category_iou[name]) == 1:
                    export.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(export/f'{name}.npz',xyz=xyz[row],target=target[row],
                                        prediction=predicted,semantic_mask=target[row] != 50,
                                        category=name,h5_row=start+row,condition=path.stem)
    observed = {name:float(np.mean(items)) for name,items in category_iou.items() if items}
    return {'condition':path.stem,'shapes':count,'native_points_per_shape':points,
            'point_accuracy':correct/scored,'instance_mIoU':float(np.mean([r['iou'] for r in records])),
            'class_mIoU':float(np.mean(list(observed.values()))),'per_category_iou':observed,
            'semantic_points_scored':scored,'marker_50_points_ignored_in_metrics':ignored,
            'all_points_including_marker_50_used_for_inference':True,
            'normalization':'Official stored coordinates unchanged; cast to float32 only',
            'protocol':'Course-project native-point evaluation; not certified official leaderboard reproduction',
            'per_shape':records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'data/shapenet_c')
    parser.add_argument('--device',choices=['auto','mps','cuda','cpu'],default='auto')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    device = choose_device(args.device)
    checkpoint_path = args.run/'best.pth'
    with checkpoint_path.open('rb') as handle:
        checkpoint_hash = hashlib.file_digest(handle,'sha256').hexdigest()
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    model = get_model(part_num=50,normal_channel=False).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    out = args.run/('shapenet_c_smoke' if args.limit else 'shapenet_c')
    out.mkdir(parents=True,exist_ok=True)
    results = []
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for condition in args.conditions:
        destination = out/f'{condition}.json'
        data_path = args.data/f'{condition}.h5'
        with data_path.open('rb') as handle:
            data_hash = hashlib.file_digest(handle,'sha256').hexdigest()
        if args.resume and destination.exists():
            result = json.loads(destination.read_text())
            if result['checkpoint_sha256'] != checkpoint_hash or result['shapes'] != (min(2874,args.limit) if args.limit else 2874):
                raise ValueError('Stored evaluation belongs to another checkpoint or sample limit')
            if result.get('evaluation_code_sha256') != code_hash or result.get('data_sha256') != data_hash:
                raise ValueError('Stored evaluation belongs to another metric implementation or data file')
        else:
            started = time.perf_counter()
            export = out/'predictions'/condition if not args.limit and condition in EXPORT_CONDITIONS else None
            result = evaluate_h5(model,args.data/f'{condition}.h5',device,args.batch_size,args.limit,export)
            synchronize(device)
            result.update(checkpoint_epoch=checkpoint['epoch'],checkpoint_sha256=checkpoint_hash,
                          seconds=time.perf_counter()-started,backend=str(device),smoke_only=bool(args.limit),
                          evaluation_code_sha256=code_hash,data_sha256=data_hash)
            temporary = destination.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(result,indent=2)+'\n')
            temporary.replace(destination)
        results.append(result)
        print(json.dumps({key:result[key] for key in ['condition','shapes','native_points_per_shape','instance_mIoU','class_mIoU','point_accuracy','seconds']}),flush=True)
        (out/'progress.json').write_text(json.dumps({'completed_conditions':len(results),'total_conditions':len(args.conditions),
                                                   'last_condition':condition,'checkpoint_epoch':checkpoint['epoch']},indent=2)+'\n')
    fields = ['condition','shapes','native_points_per_shape','instance_mIoU','class_mIoU','point_accuracy','semantic_points_scored','marker_50_points_ignored_in_metrics','seconds']
    with (out/'condition_metrics.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps({'status':'evaluation_complete','conditions':len(results),'smoke_only':bool(args.limit)}),flush=True)


if __name__ == '__main__':
    main()
