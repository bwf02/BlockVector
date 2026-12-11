from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
v=json.loads((p/'holdout-validation.json').read_text())
keys=['fixed_1','frozen-rank-model.json','frozen-neighbor-model.json'];labels=['Fixed k=1','Physical-inspired score','Nearest-workload predictor'];colors=['#999999','#CC6677','#4477AA']
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for ax,field,title in zip(axs,['gm_slowdown','worst_slowdown'],['Geometric-mean excess latency','Worst-case excess latency']):
 vals=[100*(v['summary'][k][field]-1) for k in keys]
 ax.bar(range(3),vals,color=colors,width=.55)
 for i,y in enumerate(vals):ax.text(i,y+.04,f'{y:.2f}%',ha='center',fontsize=11)
 ax.set_xticks(range(3),['Fixed k=1','Physical\nscore','Nearest\nworkload']);ax.set_ylabel('Excess over best measured depth (%)');ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.set_ylim(0,max(vals)*1.22+.1)
fig.suptitle('Unseen shapes: predictions frozen before reading timings',fontsize=13)
fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(p/'holdout-comparison.png',dpi=180)
