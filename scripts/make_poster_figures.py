#!/usr/bin/env python
"""Poster figures (Fig 1-4) from saved result JSONs. No training; every number is read from the files.

This is the exact plotting code that produced results/figures/poster/ in the research workspace on
2026-12-02 (it was run inline at the time); only the input and output paths are now arguments.

  as733_map_mrr_{val,test}  AS-733 EvolveGCN-O, MAP and MRR, mean of 3 seeds
  sbm50_map_{val,test}      SBM50 MAP, EvolveGCN-O and -H, mean of 3 seeds
  delta_table               validation MAP change vs uncompressed, all five datasets
  uci_delta                 UCI-Message % change in validation MAP
Arms: Uncompressed, C + mult_b32, D + soft_mean, D + mult_b32. Prints every number it plots.

Run: python scripts/make_poster_figures.py [--runs results/q75_runs] [--pairs reference/q75_compression/pairs_six_methods.csv]
                                           [--out outputs/figures/poster]
"""
import argparse
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
from paths import OUT as _OUT, ROOT as _ROOT  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--runs", default=str(_ROOT / "results" / "q75_runs"))
_ap.add_argument("--pairs", default=str(_ROOT / "reference" / "q75_compression" / "pairs_six_methods.csv"))
_ap.add_argument("--out", default=str(_OUT / "figures" / "poster"))
_args = _ap.parse_args()
import json, glob, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path(_args.runs); OUT=Path(_args.out); OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[1234,1235,1236]
ARMS=[('uncompressed','Uncompressed'),('C_mult_b32','C + mult_b32'),('D_soft_mean','D + soft_mean'),('D_mult_b32','D + mult_b32')]
COL={'uncompressed':'#B4BBC4','C_mult_b32':'#5B7FA6','D_soft_mean':'#1F6E73','D_mult_b32':'#E0A040'}
DS=[('autonomous_syst','AS-733'),('sbm50','SBM50'),('uc_irv_mess','UCI-Message'),('bitcoinalpha','Bitcoin-Alpha'),('bitcoinotc','Bitcoin-OTC')]
VN={'egcn_o':'EvolveGCN-O','egcn_h':'EvolveGCN-H'}
plt.rcParams.update({'font.family':'serif','font.size':12,'axes.titlesize':12,'axes.labelsize':12,'legend.fontsize':11,'xtick.labelsize':12,'ytick.labelsize':11})
missing=[]
def get(stage,d,v,arm):
    out={}
    for s in SEEDS:
        f=R/stage/d/f'{v}__{arm}__s{s}.json'
        if f.exists():
            j=json.load(open(f)); k='val' if stage=='val' else 'test'
            out[s]=(j[f'{k}_map'],j[f'{k}_mrr'])
        else: missing.append(str(f))
    return out
def meanm(x,i): return float(np.mean([x[s][i] for s in x])) if x else None
def style(ax):
    ax.yaxis.grid(True,color='#DDDDDD',lw=0.6); ax.xaxis.grid(False); ax.set_axisbelow(True)
    for sp in ('top','right'): ax.spines[sp].set_visible(False)
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
def grouped(groups,vals,ylabel,name,ylim=None,fmt='{:.3f}'):
    fig,ax=plt.subplots(figsize=(6.5,4.0)); x=np.arange(len(groups)); w=0.2
    for i,(a,lab) in enumerate(ARMS):
        ys=[vals[g][a] for g in groups]
        for xi,y in zip(x,ys):
            if y is None: ax.text(xi+(i-1.5)*w,0,'n/a',ha='center',va='bottom',fontsize=8); continue
            b=ax.bar(xi+(i-1.5)*w,y,w,color=COL[a],label=lab if xi==0 else None,edgecolor='white',lw=0.5)
            ax.text(xi+(i-1.5)*w,y,fmt.format(y),ha='center',va='bottom',fontsize=8.5,rotation=90 if len(fmt.format(y))>5 else 0)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel(ylabel)
    if ylim: ax.set_ylim(*ylim)
    else: ax.set_ylim(0,max(v for g in groups for v in vals[g].values() if v is not None)*1.22)
    style(ax); ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=4,frameon=False,fontsize=10)
    save(fig,name)
NUM=[]  # (figure, item, value)
# ---------- Fig 1 ----------
print('=== Fig 1: AS-733, EvolveGCN-O ===')
for stage in ('val','test'):
    data={a:get(stage,'autonomous_syst','egcn_o',a) for a,_ in ARMS}
    base=data['uncompressed']
    vals={'MAP':{a:meanm(data[a],0) for a,_ in ARMS},'MRR':{a:meanm(data[a],1) for a,_ in ARMS}}
    grouped(['MAP','MRR'],vals,'score',f'as733_map_mrr_{stage}')
    for a,lab in ARMS:
        for i,m in enumerate(('MAP','MRR')):
            v=vals[m][a]; NUM.append(('Fig1 '+stage,f'{lab} {m} (mean, {len(data[a])} seeds)',f'{v:.4f}'))
    for a,lab in ARMS[1:]:
        line=[]
        for i,m in enumerate(('MAP','MRR')):
            pct=100*(vals[m][a]-vals[m]['uncompressed'])/vals[m]['uncompressed']
            wins=sum(data[a][s][i]>base[s][i] for s in SEEDS if s in data[a] and s in base)
            line.append(f'{m} {pct:+.1f}% (beats baseline on {wins}/3 seeds)')
            NUM.append(('Fig1 '+stage,f'{lab} {m} % change vs baseline / seed wins',f'{pct:+.1f}% / {wins}/3'))
        print(f'  {stage:<4} {lab:<14}: '+'; '.join(line))
# ---------- Fig 2 ----------
print('\n=== Fig 2: SBM50 MAP ===')
for stage in ('val','test'):
    vals={}; pcts=[]
    for v in ('egcn_o','egcn_h'):
        data={a:get(stage,'sbm50',v,a) for a,_ in ARMS}
        vals[VN[v]]={a:meanm(data[a],0) for a,_ in ARMS}
        for a,lab in ARMS:
            NUM.append(('Fig2 '+stage,f'SBM50 {VN[v]} {lab} MAP',f'{vals[VN[v]][a]:.4f}'))
            if a!='uncompressed': pcts.append((abs(100*(vals[VN[v]][a]-vals[VN[v]]['uncompressed'])/vals[VN[v]]['uncompressed']),VN[v],lab))
    grouped(list(vals),vals,'MAP',f'sbm50_map_{stage}',ylim=(0,0.25),fmt='{:.4f}')
    mx=max(pcts); print(f'  {stage:<4} max |% change| vs baseline = {mx[0]:.2f}% ({mx[1]}, {mx[2]})')
    NUM.append(('Fig2 '+stage,'SBM50 max |% change| vs baseline',f'{mx[0]:.2f}% ({mx[1]}, {mx[2]})'))
print('  % of snapshots merged, whole sequence (global_compression_pct, from result JSONs):')
for d,name in [('sbm50','SBM50'),('bitcoinotc','Bitcoin-OTC'),('autonomous_syst','AS-733')]:
    parts=[]
    for cfg in ('mult_b32','soft_mean'):
        vs={round(json.load(open(f))['global_compression_pct'],4) for f in glob.glob(str(R/'val'/d/f'*__[CD]_{cfg}__s*.json'))}
        assert len(vs)==1; v=vs.pop(); parts.append(f'{cfg} {v:.1f}%'); NUM.append(('Fig2 text',f'{name} % snapshots merged ({cfg})',f'{v:.2f}%'))
    print(f'    {name:<12}: '+', '.join(parts))
# ---------- Fig 3 ----------
print('\n=== Fig 3: delta val MAP table ===')
rows=[]; cells={}
for d,name in DS:
    for v in ('egcn_o','egcn_h'):
        base=get('val',d,v,'uncompressed'); bm=meanm(base,0)
        for a,lab in ARMS[1:]:
            x=get('val',d,v,a)
            delta=meanm(x,0)-bm if x and base else None
            allwin=len(x)==3 and len(base)==3 and all(x[s][0]>base[s][0] for s in SEEDS)
            cells[(d,v,a)]=(delta,allwin,len(x))
loses={d:all(cells[(d,v,a)][0]<0 for v in ('egcn_o','egcn_h') for a,_ in ARMS[1:]) for d,_ in DS}
print('  datasets losing on all arms (both models):',[n for d,n in DS if loses[d]])
fig,ax=plt.subplots(figsize=(6.5,4.6)); ax.axis('off')
text=[];colors=[];rowl=[]
for d,name in DS:
    for v in ('egcn_o','egcn_h'):
        rowl.append(f'{name} / {"O" if v=="egcn_o" else "H"}'); tr=[];cr=[]
        for a,lab in ARMS[1:]:
            delta,allwin,n=cells[(d,v,a)]
            s=f'{delta:+.4f}'.replace('-','−')+('*' if n<3 else '')
            tr.append(s); cr.append('#D9F0D3' if delta>0 else ('#F6D0D0' if delta<0 and loses[d] else 'white'))
            NUM.append(('Fig3',f'{name} {VN[v]} {lab} Δ val MAP (all-3-seed win)',f'{delta:+.5f} ({"yes" if allwin else "no"})'))
        text.append(tr);colors.append(cr)
tb=ax.table(cellText=text,cellColours=colors,rowLabels=rowl,colLabels=[l for _,l in ARMS[1:]],loc='center',cellLoc='center')
tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1,1.55)
for (r,c),cell in tb.get_celld().items():
    cell.set_edgecolor('#BBBBBB')
    if r==0: cell.set_text_props(weight='bold')
    if r>0 and c>=0:
        d=DS[(r-1)//2][0]; v=('egcn_o','egcn_h')[(r-1)%2]
        if cells[(d,v,ARMS[1+c][0])][1]: cell.set_text_props(weight='bold')
ax.set_title('Δ validation MAP vs uncompressed (mean of 3 seeds)',pad=6)
fig.text(0.5,0.02,'Bold: beats baseline on all 3 seeds.  Green: mean > 0.  Red: < 0 on a dataset that loses on every arm.',ha='center',fontsize=9)
save(fig,'delta_table')
starred=[k for k,v in cells.items() if v[2]<3]; print('  cells with <3 seeds:',starred or 'none')
print('  bold cells (all 3 seeds beat baseline):',[f'{n}/{v[-1].upper()}/{a}' for (d,v,a),c in cells.items() for dd,n in DS if dd==d and c[1]])
# ---------- Fig 4 ----------
print('\n=== Fig 4: UCI-Message % change in val MAP ===')
fig,ax=plt.subplots(figsize=(6.5,4.0)); x=np.arange(3); w=0.35
UC={'egcn_o':'#B23A48','egcn_h':'#E3A0A8'}; ymin=0
for i,v in enumerate(('egcn_o','egcn_h')):
    base=get('val','uc_irv_mess',v,'uncompressed'); bm=meanm(base,0)
    print(f'  baseline val MAP {VN[v]}: {bm:.4f} ({len(base)} seeds)'); NUM.append(('Fig4',f'UCI baseline val MAP {VN[v]}',f'{bm:.4f}'))
    for j,(a,lab) in enumerate(ARMS[1:]):
        pct=100*(meanm(get('val','uc_irv_mess',v,a),0)-bm)/bm; ymin=min(ymin,pct)
        ax.bar(j+(i-0.5)*w,pct,w,color=UC[v],label=VN[v] if j==0 else None,edgecolor='white',lw=0.5)
        ax.text(j+(i-0.5)*w,pct,f'{pct:.1f}%'.replace('-','−'),ha='center',va='top',fontsize=10)
        NUM.append(('Fig4',f'UCI {VN[v]} {lab} % change val MAP',f'{pct:+.2f}%'))
ax.axhline(0,color='black',lw=0.8); ax.set_ylim(ymin*1.3,0.5); ax.set_xticks(x); ax.set_xticklabels([l for _,l in ARMS[1:]])
ax.set_ylabel('% change in val MAP'); style(ax); ax.spines['bottom'].set_visible(False); ax.tick_params(axis='x',length=0)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.1),ncol=2,frameon=False)
save(fig,'uci_delta')
grid=[json.load(open(f)) for f in glob.glob(str(R/'val'/'uc_irv_mess'/'*__[CD]_*__s*.json'))]
base1234={v:json.load(open(R/'val'/'uc_irv_mess'/f'{v}__uncompressed__s1234.json'))['val_map'] for v in ('egcn_o','egcn_h')}
g1=[j for j in grid if j['seed']==1234]; lost1=sum(j['val_map']<base1234[j['variant']] for j in g1)
print(f'  full UCI grid (seed 1234 only; C/D x 6 configs x O/H): {lost1}/{len(g1)} runs lost val MAP vs the seed-1234 baseline; seeds used: 1')
basem={v:meanm(get('val','uc_irv_mess',v,'uncompressed'),0) for v in ('egcn_o','egcn_h')}
lostall=sum(j['val_map']<basem[j['variant']] for j in grid)
print(f'  all UCI compressed runs incl. multi-seed shortlist: {lostall}/{len(grid)} below the 3-seed mean baseline')
NUM.append(('Fig4 text','UCI full grid runs losing val MAP',f'{lost1}/{len(g1)} (1 seed: 1234)'))
p=pd.read_csv(_args.pairs)
for d,name in [('uc_irv_mess','UCI-Message'),('autonomous_syst','AS-733')]:
    q=p[p.dataset==d]; print(f'  mean J_V {name}: {q.J_V.mean():.4f} over {len(q)} consecutive pairs (train pairs only: {q[q.split=="train"].J_V.mean():.4f})')
    NUM.append(('Fig4 text',f'mean J_V {name} (all pairs)',f'{q.J_V.mean():.4f}'))
print('\nmissing result files:',missing or 'none')
print('\n=== Every number used ===')
print(pd.DataFrame(NUM,columns=['figure','item','value']).to_string(index=False))
