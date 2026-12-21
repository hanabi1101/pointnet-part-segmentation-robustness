from pathlib import Path
import argparse
import csv
import gzip
import json
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--a', type=Path, required=True, help='Path to A_pooling')
parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parent/'tables')
args = parser.parse_args()
root = args.a/'tables'
base = args.base
res = base/'results'
meta = json.loads((res/'settings.json').read_text())
assert meta['sha256'] == json.loads((root/'audit.json').read_text())['run']['checkpoint']
assert meta['limit'] == 0 and meta['angle']==15 and meta['temperature']==.1
with gzip.open(root/'paired_objects.csv.gz','rt') as f:
    data = {(r['condition'],r['h5_row']):r for r in csv.DictReader(f)}
assert len(data) == 36*2874
methods = ['original','mean','weighted','sor','sor_mean','sor_weighted']
families = ['rotate','add_global','add_local','jitter','dropout_global','dropout_local','scale']
keys = ['clean']+[f'{family}_{i}' for family in families for i in range(5)]
assert set(p.stem for p in res.glob('*.csv')) == set(keys)
scores = []
audit = []
for key in keys:
    with (res/(key+'.csv')).open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r['row']) for r in rows] == list(range(2874))
    refs = [data[key,r['row']] for r in rows]
    categories = np.array([r['category'] for r in rows])
    assert all(x['category'] == y['category'] for x,y in zip(rows,refs))
    if scores:
        assert np.array_equal(categories,first)
    first = categories
    arr = np.array([[float(r[m]) for m in methods] for r in rows])*100
    assert np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 100
    scores.append(arr)
    for index,col in [(0,'original_iou_pct'),(3,'all_sor_iou_pct')]:
        a = np.array([float(r[col]) for r in refs])
        b = arr[:,index]
        audit.append([key,methods[index],len(a),a.mean(),b.mean(),(b-a).mean(),
                      abs(b-a).mean(),abs(b-a).max()])
scores = np.stack(scores)


def write(name,header,rows):
    with (base/name).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


write('A_comparison.csv',['condition','method','n','A_pct','local_pct','delta_pp',
                          'mean_abs_shape_delta_pp','max_abs_shape_delta_pp'],audit)
write('conditions.csv',['condition',*methods],[[k,*v.mean(0)] for k,v in zip(keys,scores)])
groups = {'clean': scores[0]}
for j,name in enumerate(families):
    groups[name] = scores[1+5*j:6+5*j].mean(0)
groups['all_35'] = scores[1:].mean(0)
groups['non_rotation_30'] = scores[6:].mean(0)
write('families.csv',['group',*methods],[[k,*v.mean(0)] for k,v in groups.items()])
write('all_categories.csv',['group','category','shapes',*methods],
      [[k,c,int((categories==c).sum()),*v[categories==c].mean(0)]
       for k,v in groups.items() for c in sorted(set(categories))])
comparisons = [(2,0),(2,1),(3,0),(5,3),(5,4),(5,0),(5,2)]
rng = np.random.default_rng(42)
# Resample whole objects. Keep severity levels and methods paired within each draw.
delta = np.stack([v[:,i]-v[:,j] for v in groups.values() for i,j in comparisons],axis=1)
boot = []
for _ in range(30):
    ids = rng.integers(len(delta),size=(100,len(delta)))
    counts = np.stack([np.bincount(idx,minlength=len(delta)) for idx in ids])
    boot.append(counts @ delta / len(delta))
lo,hi = np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
tests = []
for n,(key,i,j) in enumerate((k,i,j) for k in groups for i,j in comparisons):
    d = delta[:,n]
    tests.append([key,methods[i],methods[j],d.mean(),lo[n],hi[n],
                  int((d>1e-8).sum()),int((abs(d)<=1e-8).sum()),int((d< -1e-8).sum())])
write('paired.csv',['group','method','reference','gain_pp','lower','upper','better','tied','worse'],tests)
print('Max condition mean difference vs A:', max(abs(r[5]) for r in audit))
for k,v in groups.items():
    print(k, np.round(v.mean(0),4))
