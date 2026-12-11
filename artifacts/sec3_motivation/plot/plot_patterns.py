#!/usr/bin/env python3
import json
import pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=pathlib.Path(__file__).resolve().parents[2]
out=root/'results/3090-patterns-v1'
rows=json.loads((out/'summary.json').read_text())
d={tuple(r[x] for x in ('M','N','K','V','sparse','stage')):r['us'] for r in rows}
shapes=sorted({(r['M'],r['K']) for r in rows})
fig,axes=plt.subplots(1,3,figsize=(10,9),sharey=True,layout='constrained')
values=[]
for v in (16,32,128):
 values.append(np.array([[d[m,n,k,v,1,2]/d[m,n,k,v,0,2] for n in (32,128,512)] for m,k in shapes]))
span=max(abs(np.concatenate(values)-1).max(),.05)
for ax,v,data in zip(axes,(16,32,128),values):
 im=ax.imshow(data,cmap='RdBu',vmin=1-span,vmax=1+span,aspect='auto')
 ax.set_title(f'V = {v}');ax.set_xticks(range(3),['32','128','512']);ax.set_xlabel('Output width N')
 ax.set_yticks(range(len(shapes)),[f'{m} × {k}' for m,k in shapes])
 for i in range(len(shapes)):
  for j in range(3):ax.text(j,i,f'{data[i,j]:.2f}',ha='center',va='center',fontsize=8)
axes[0].set_ylabel('A dimensions M × K')
fig.colorbar(im,ax=axes,label='Sparse / Dense latency (higher favors compacted Dense)',shrink=.75)
fig.suptitle('RTX 3090: matched double-buffer kernels\nSynthetic tile-varying 2:4 masks on historical benchmark dimensions',fontsize=12)
fig.savefig(out/'speedup.png',dpi=180);fig.savefig(out/'speedup.pdf')
