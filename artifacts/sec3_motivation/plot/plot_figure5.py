from pathlib import Path
import json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os, sys
b=Path(__file__).resolve().parent;root=b.parent.parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else (root/'results/sec3_motivation')
out.mkdir(parents=True,exist_ok=True)
res_root=Path(os.environ.get('BV_RESULTS_DIR', str(root/'results')))
ks=res_root/'3090-llm-mlp-v2/summary.json';ts=res_root/'3090-motivation-graph/summary.json'
kall=json.loads(ks.read_text())['results'];k=sorted(kall,key=lambda x:-x['speedup'])[:8]
pairs={}
for row in json.loads(ts.read_text()):
 if row['kind']=='instruction':pairs.setdefault((row['blocks'],row['warps'],row['chains']),{})[row['algorithm']]=row
tall=[]
for key,v in pairs.items():
 d=v['mma_m16n8k16'];s=v['mma_sp_m16n8k32'];tall.append({'blocks':int(key[0]),'warps':int(key[1]),'chains':int(key[2]),'dense':d,'sparse':s,'speedup':s['median_us']/d['median_us']})
t=sorted(tall,key=lambda x:-x['speedup'])[:8]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.linewidth':.7})
colors=['#E98F86','#8B78D5']
def dim(n):return f'{n/1024:g}k'
def draw(ax,kind):
 rows=k if kind=='kernel' else t;x=np.arange(len(rows));w=.32
 if kind=='kernel':
  d=[r['H']*r['K']*r['W']/r['dense_us']/1e6 for r in rows];s=[r['H']*r['K']*r['W']/r['sparse_us']/1e6 for r in rows];labels=[f"{dim(r['H'])}×{dim(r['K'])}\n({dim(r['W'])})" for r in rows];xlabel='H × K (W)'
 else:
  d=[r['dense']['useful_tflops'] for r in rows];s=[r['sparse']['useful_tflops'] for r in rows];labels=[f"{r['blocks']}/{r['warps']}/{r['chains']}" for r in rows];xlabel='CTAs / Warps / Chains'
 ax.bar(x-w/2,d,w,label='DETC SpMM' if kind=='kernel' else 'DETC MMA',color=colors[0],edgecolor='#333333',linewidth=.6)
 ax.bar(x+w/2,s,w,label='SPTC SpMM' if kind=='kernel' else 'SPTC MMA',color=colors[1],edgecolor='#333333',linewidth=.6)
 maxv=max(d+s)
 for i,r in enumerate(rows):ax.text(i,max(d[i],s[i])+maxv*.035,f"{r['speedup']:.2f}×" if kind=='kernel' else f"{r['speedup']:.3f}×",ha='center',fontsize=6.5,fontweight='bold')
 ax.set_xticks(x,labels);ax.tick_params(axis='x',labelsize=6.5);
 if True:plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor')
 ax.set_xlabel(xlabel,labelpad=3);ax.set_ylabel('Useful throughput (TFLOP/s)');ax.set_ylim(0,maxv*1.23);ax.set_axisbelow(True);ax.grid(axis='y',color='#DADDE2',linewidth=.5);ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(0,1.015),handlelength=1.1,columnspacing=1.1)
 return d,s
for kind,name in [('kernel','kernel_level_throughtput'),('tc','tc_level_throughtput')]:
 fig,ax=plt.subplots(figsize=(4.6,2.75));draw(ax,kind);fig.tight_layout(pad=.7);fig.savefig(out/(name+'.pdf'));fig.savefig(b/(name+'-new.png'),dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9.4,3.25));draw(axs[0],'kernel');draw(axs[1],'tc');axs[0].set_title('(a) Kernel level',loc='left',fontsize=10,pad=6);axs[1].set_title('(b) TC level (register-only)',loc='left',fontsize=10,pad=6);fig.tight_layout(pad=.6,w_pad=1.2);fig.savefig(b/'figure5-preview.png',dpi=180);plt.close(fig)
manifest={'selection':'Top 8 kernel and top 8 TC configurations by T_sparse / T_dense, independently within each complete suite; illustrative post-hoc subset, not an aggregate performance claim.','kernel_source':str(ks),'tc_source':str(ts),'source_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [ks,ts]},'kernel_all_18':kall,'tc_all_12':tall,'kernel_selected':k,'tc_selected':t,'useful_flops':'Kernel H*K*W for 2:4; register MMA 4096 per instruction for both paths; sparse dense-equivalent throughput would be twice useful throughput.','tc_iterations':256}
(b/'figure5-data.json').write_text(json.dumps(manifest,indent=2))
print('Selected kernel ratios:', [r['speedup'] for r in k])
