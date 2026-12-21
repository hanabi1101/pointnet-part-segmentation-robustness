"""Build the full benchmark report and figures from analyze.py and benchmark.py."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parent/'tables')
base = parser.parse_args().base
methods = ['original','mean','weighted','sor','sor_mean','sor_weighted']
families = ['rotate','add_global','add_local','jitter','dropout_global','dropout_local','scale']
labels = ['Rotation','Global addition','Local addition','Jitter','Global dropout','Local dropout','Scale']
colors = ['#34495e','#c45f25','#18756b','#8156a3']
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})


def read(name):
    with (base/name).open() as f:
        return list(csv.DictReader(f))


def scores(filename, key):
    return {r[key]:np.array([float(r[m]) for m in methods]) for r in read(filename)}


groups = scores('families.csv','group')
cond = scores('conditions.csv','condition')
pairs = {(r['group'],r['method'],r['reference']):r for r in read('paired.csv')}
times = read('timings.csv')
audit = read('A_comparison.csv')
max_gap = max(abs(float(r['delta_pp'])) for r in audit)
overall = groups['all_35']


def page(n,title):
    fig = plt.figure(figsize=(8.27,11.69))
    fig.text(.075,.95,'POINTNET     /     SHAPENET-C PART SEGMENTATION',fontsize=10,color='#18756b',weight='bold')
    fig.text(.075,.897,title,fontsize=21,weight='bold',color='#17344b')
    fig.text(.075,.045,'Changle Li',fontsize=9,color='#34495e')
    fig.text(.92,.045,f'{n} / 3',ha='right',fontsize=9)
    return fig


def text(y,t,size=10.5,bold=False):
    fig.text(.075,y,t,fontsize=size,va='top',weight='bold' if bold else 'normal',
             color='#17344b',linespacing=1.42)


def table(rect,header,rows,widths,highlight=()):
    ax = fig.add_axes(rect)
    ax.axis('off')
    tab = ax.table(cellText=rows,colLabels=header,cellLoc='center',bbox=[0,0,1,1],colWidths=widths)
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d6eae7' if i==0 or i in highlight else ('#eff4f8' if i%2 else 'white'))
        if i==0 or i in highlight:
            cell.set_text_props(weight='bold')


def effects(ax):
    values = np.array([groups[k][5]-groups[k][3] for k in families])
    y = np.arange(7)
    ax.barh(y,values,color=['#18756b' if v>=0 else '#c45f25' for v in values],height=.62)
    ax.set_yticks(y,labels)
    ax.axvline(0,color='#34495e',lw=.8)
    ax.set_xlim(min(values.min(),0)-.85,values.max()+.9)
    ax.invert_yaxis()
    ax.set_xlabel('Change in instance mIoU when adding weighted voting to SOR (pp)')
    for i,v in enumerate(values):
        ax.text(v+(.07 if v>=0 else -.07),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center')


def curves(axes):
    for ax,key,label in zip(axes,families,labels):
        v = np.array([cond[f'{key}_{j}'] for j in range(5)])
        for idx,color,name,style in zip([0,2,3,5],colors,['Original','Weighted','SOR','SOR + weighted'],['o-','s--','^-','d--']):
            ax.plot(range(1,6),v[:,idx],style,ms=3,lw=1.35,label=name,color=color)
        ax.set_title(label,fontsize=10,loc='left',weight='bold')
        ax.set_xticks(range(1,6))
        ax.tick_params(labelsize=8)
        ax.grid(axis='y',alpha=.2)
    axes[-1].axis('off')
    axes[-1].legend(*axes[0].get_legend_handles_labels(),loc='center',frameon=False)


pdf_dir = base.parent/'output'/'pdf'
pdf_dir.mkdir(parents=True, exist_ok=True)
with PdfPages(pdf_dir/'PointNet_B_results.pdf') as pdf:
    fig = page(1,'Rotation voting across 35 corruptions')
    text(.858,f'Across the 35 conditions, original PointNet scored {overall[0]:.2f}% and SOR scored {overall[3]:.2f}%.\nAdding entropy-weighted voting to SOR yielded {overall[5]:.2f}% ({overall[5]-overall[3]:+.2f} percentage points vs SOR).\nThe clean evaluation is reported separately. All scores are instance mIoU.',11)
    keys = ['clean',*families,'all_35','non_rotation_30']
    names = ['Clean',*labels,'All 35','Other 30']
    table([.061,.482,.878,.28],['Input','Original','Mean','Weighted','SOR','SOR + mean','SOR + wt.'],
          [[n,*[f'{v:.2f}' for v in groups[k]]] for n,k in zip(names,keys)],
          [.22,.12,.1,.14,.10,.16,.16],(9,))
    text(.464,'Mean uses equal view weights. Other 30 excludes rotation. Each family averages five levels.',9)
    effects(fig.add_axes([.255,.166,.653,.246]))
    text(.105,'Voting gained 3.80 pp on rotation but lost 0.47 pp across the other 30 conditions.\nThe small overall advantage comes entirely from rotation. Clean mIoU fell by 0.56 pp vs SOR.',9.5)
    pdf.savefig(fig)
    plt.close(fig)
    fig = page(2,'How the effect changes with severity')
    text(.857,'The horizontal axis shows severity from 1 to 5. The vertical axis shows instance mIoU (%).\nEach panel uses its own vertical range to make small changes visible.',10.5)
    axes = [fig.add_axes([.13+.442*(i%2),.654-.177*(i//2),.345,.124]) for i in range(8)]
    curves(axes)
    text(.081,'Each point averages 2,874 objects. All methods use native point counts and the known category.',9)
    pdf.savefig(fig)
    plt.close(fig)
    fig = page(3,'Paired comparisons and inference cost')
    text(.857,'The intervals below resample 2,874 objects 3,000 times using seed 42, keeping methods\nand conditions together for each object. Changes and intervals are in percentage points.',10.5)
    rows = []
    for k,n,i,j in [('all_35','All 35',5,0),('all_35','All 35',5,3),('all_35','All 35',2,0),
                    ('rotate','Rotation',2,0),('rotate','Rotation',2,1),('rotate','Rotation',5,3),
                    ('non_rotation_30','Other 30',5,3),('clean','Clean',5,3)]:
        r = pairs[k,methods[i],methods[j]]
        short = ['Original','Mean','Weighted','SOR','SOR + mean','SOR + weighted']
        rows.append([n,short[i]+' vs '+short[j],f"{float(r['gain_pp']):+.2f}",
                     f"{float(r['lower']):+.2f} to {float(r['upper']):+.2f}"])
    table([.07,.58,.86,.206],['Input','Comparison','Change','95% interval'],rows,[.18,.43,.14,.25])
    text(.555,'Inference time on clean shapes',13,True)
    latency = []
    for k,n in [('original','Original'),('sor','SOR'),('weighted','Weighted'),('sor_weighted','SOR + weighted')]:
        v = [float(r['ms_per_shape']) for r in times if r['method']==k]
        assert len(v)==20
        latency.append([n,7 if 'weighted' in k else 1,f'{np.mean(v):.2f}',f'{np.median(v):.2f}'])
    table([.07,.394,.86,.128],['Method','Passes','Mean ms / shape','Median ms / shape'],latency,[.3,.15,.275,.275])
    text(.375,'RTX 5060 Laptop GPU, batch size 16. Timings use 20 batches after warmup, synchronized\nwith CPU prediction transfer. Mask computation is included for SOR. Loading and scoring\nare excluded. Each method runs separately with inputs already on the GPU.',9.7)
    text(.293,'Protocol and limitations',13,True)
    text(.256,'One PointNet checkpoint (seed 42, epoch 26). Views comprise the input and ±15° around\neach axis. We normalize probabilities over valid parts, then weight each view by exp(−H/0.1),\nwhere H is its mean point entropy in nats. Added points enter inference and entropy but\nlabel 50 is excluded from scoring. SOR masks the three max pools using eight neighbors.\n\nThe maximum condition-mean discrepancy against Part A for original and SOR was\n'+f'{max_gap:.4f} pp. Intervals describe object sampling for this checkpoint. The rotation study was\nmotivated by observed test results. These exploratory intervals have no multiplicity correction.',9.6)
    pdf.savefig(fig)
    plt.close(fig)
fig,ax = plt.subplots(figsize=(9,4.5),layout='constrained')
effects(ax)
figure_dir = base.parent/'figures'
figure_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_dir/'voting_effect.png',dpi=200)
plt.close(fig)
fig,axes = plt.subplots(2,4,figsize=(13,6),layout='constrained')
curves(axes.ravel())
fig.supxlabel('Severity')
fig.supylabel('Instance mIoU (%)')
fig.savefig(figure_dir/'severity.png',dpi=200)
