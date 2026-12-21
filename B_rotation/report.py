from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'tables'/'results')
args = parser.parse_args()
base = args.results.parent
out = args.results
meta = json.loads((out/'settings.json').read_text())
assert meta['limit']==0 and meta['angle']==15 and meta['temperature']==.1 and meta['epoch']==26
names = ['Original','Mean','Weighted','SOR','SOR + mean','SOR + weighted']
keys = ['clean'] + [f'rotate_{i}' for i in range(5)]
data = []
for key in keys:
    with (out/f'{key}.csv').open() as f:
        records = list(csv.reader(f))[1:]
    assert len(records) == 2874
    ids = [(r[0],r[1]) for r in records]
    if data:
        assert ids == first
    first = ids
    data.append(np.array([r[3:] for r in records],float)*100)
data = np.stack(data)
assert np.isfinite(data).all() and data.min() >= 0 and data.max() <= 100
reference = {r['condition']:float(r['instance_mIoU'])*100 for r in csv.DictReader(open(args.repo/'results/A_baseline_seed42_p2048/condition_metrics.csv'))}
diff = max(abs(reference[k]-a[:,0].mean()) for k,a in zip(keys,data))
print('Max baseline difference pp:',diff)
averages = np.vstack((data.mean(1), data[1:].mean((0,1))))
print(np.round(averages,3))
with (base/'summary.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['instance mIoU (%)']+names)
    w.writerows([[k,*r] for k,r in zip(keys+['rotate_mean'],averages)])
rng = np.random.default_rng(42)
def paired(x):
    means = np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(30)])
    low, high = np.percentile(means,[2.5,97.5])
    return f'{x.mean():+.2f} pp   [{low:+.2f}, {high:+.2f}]'
pdf_dir = base.parent/'output'/'pdf'
pdf_dir.mkdir(parents=True, exist_ok=True)
with PdfPages(pdf_dir/'Rotation_results.pdf') as pdf:
    fig = plt.figure(figsize=(8.27,11.69))
    def write(y,t,size=11,bold=False,x=.075):
        fig.text(x,y,t,fontsize=size,weight='bold' if bold else 'normal',color='#17344b',va='top',linespacing=1.4)
    write(.95,'POINTNET    /    SHAPENET-C PART SEGMENTATION                       CHANGLE LI',10,True)
    write(.907,'Rotation voting with frozen weights',22,True)
    write(.855,'Seven views per shape include the original and ±15° around each Cartesian axis.\nEach point keeps its index. We average category-valid probabilities equally or weight\neach view by exp(−H / 0.1), where H is mean point entropy in nats.',10.5)
    ax = fig.add_axes([.11,.535,.81,.225])
    for i,color,marker in [(0,'#334155','o'),(1,'#c5652e','s'),(2,'#00766c','^'),(5,'#7754ac','x')]:
        ax.plot(range(1,6),averages[1:6,i],label=names[i],color=color,marker=marker,ls='--' if i==5 else '-')
    ax.set(xticks=range(1,6),xlabel='Rotation severity',ylabel='Instance mIoU (%)')
    ax.legend(frameon=False,fontsize=9,ncol=2)
    ax.grid(axis='y',alpha=.18)
    ax.spines[['right','top']].set_visible(False)
    table = fig.add_axes([.06,.29,.88,.18])
    table.axis('off')
    tab = table.table(cellText=[[k,*[f'{n:.2f}' for n in row]] for k,row in zip(['Clean','Level 1','Level 2','Level 3','Level 4','Level 5','Rot. mean'],averages)],colLabels=['mIoU (%)',*names],cellLoc='center',bbox=[0,0,1,1],colWidths=[.14,.12,.11,.14,.10,.17,.22])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d6eae7' if i in (0,7) else ('#f1f5f9' if i%2 else 'white'))
    write(.266,'Paired differences and 95% bootstrap intervals',13,True)
    for y,name,d in [(.235,'Weighted vs original, rotation',data[1:,:,2]-data[1:,:,0]),(.21,'Weighted vs mean, rotation',data[1:,:,2]-data[1:,:,1]),(.185,'SOR + weighted vs SOR, rotation',data[1:,:,5]-data[1:,:,3]),(.16,'Weighted vs original, clean',data[:1,:,2]-data[:1,:,0])]:
        write(y,name,10)
        write(y,paired(d.mean(0)),10,True,.54)
    write(.12,'Each interval resamples 2,874 objects 3,000 times, keeping all levels of an object together.\nOne checkpoint (seed 42, epoch 26). SOR follows the Part A pooling protocol.\nThis exploratory comparison covers clean and five rotation levels only. It does not estimate\nperformance across all 35 corruptions or variation across training seeds.',9.4)
    pdf.savefig(fig)
    plt.close(fig)
    categories = np.array([name for _,name in ids])
    grouped = []
    for category in sorted(set(categories)):
        select = categories == category
        clean = data[0,select].mean(0)
        rot = data[1:,select].mean((0,1))
        grouped.append([category,int(select.sum()),rot[0],rot[2],rot[2]-rot[0],clean[2]-clean[0]])
    grouped.sort(key=lambda row:row[4], reverse=True)
    with (base/'categories.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Category','Shapes','Original rotation %','Weighted rotation %','Rotation gain pp','Clean gain pp'])
        writer.writerows(grouped)
    fig = plt.figure(figsize=(8.27,11.69))
    write(.95,'POINTNET    /    SHAPENET-C PART SEGMENTATION                       CHANGLE LI',10,True)
    write(.906,'Which categories benefit?',22,True)
    write(.847,'Each row compares entropy-weighted voting with the original PointNet, both without SOR.\nRotation scores average all five levels for the same objects. Changes are percentage points.',10)
    t = fig.add_axes([.065,.335,.87,.44])
    t.axis('off')
    cells = [[name,str(n),f'{a:.2f}',f'{b:.2f}',f'{c:+.2f}',f'{d:+.2f}'] for name,n,a,b,c,d in grouped]
    tab = t.table(cellText=cells,colLabels=['Category','Shapes','Original %','Weighted %','Rotation Δ','Clean Δ'],cellLoc='center',bbox=[0,0,1,1],colWidths=[.21,.12,.16,.18,.17,.16])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d6eae7' if i==0 else ('#f1f5f9' if i%2 else 'white'))
    write(.30,'Interpretation',14,True)
    write(.26,f'Weighted voting improved the rotation average in {sum(r[4]>0 for r in grouped)} of 16 categories. Across all objects,\nthe change was {averages[-1,2]-averages[-1,0]:+.2f} points for rotation and {averages[0,2]-averages[0,0]:+.2f} points for clean inputs. The overall\nscore weights every object equally, so larger categories contribute more. Estimates for\nsmall categories are less precise.',10.5)
    write(.157,'Reproduction check',13,True)
    write(.12,f'The largest absolute difference between our CUDA baseline and the released baseline\nwas {diff:.4f} percentage points across six condition means. All comparisons use the local\nrerun. Seven views require seven forward passes per method. Code and per-object scores\nare included with this report.',10)
    pdf.savefig(fig)
    plt.close(fig)
