import csv, hashlib, json, argparse
from pathlib import Path
import numpy as np, h5py

parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
inventory = list(csv.DictReader((args.repo/'shapenet_c_file_inventory.csv').open()))
assert len(inventory)==36
with h5py.File(args.data/'clean.h5') as f:
    cats=f['label'][:].reshape(-1)
    reference=f['pid'][:]
report={}
for row in inventory:
    name=row['file']
    path=args.data/name
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==row['sha256'], name
    with h5py.File(path) as f:
        assert np.array_equal(cats,f['label'][:].reshape(-1))
        pid=f['pid'][:]
        assert len(pid)==2874
        if name.startswith('rotate'):
            assert np.array_equal(pid,reference)
        report[name]=dict(sha256=digest,shapes=len(pid),points=pid.shape[1],ignored=int((pid==50).sum()))
args.out.write_text(json.dumps(report,indent=2))
print(len(report),'files verified')
