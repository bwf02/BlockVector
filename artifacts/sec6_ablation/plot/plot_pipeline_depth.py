from pathlib import Path
import json,collections,statistics,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];out=root/'results/3090-r1-8-depth-20261026'
sums=json.loads((out/'depth-summary.json').read_text());raw=json.loads((out/'process-medians.json').read_text())
gm=lambda xs:math.exp(statistics.mean(map(math.log,xs)))
fig,axs=plt.subplots(2,2,figsize=(10,6),sharex=True)
shapes=sorted({(s['H'],s['K'],s['W']) for s in sums})
for ax,shape in zip(axs.flat,shapes):
 for sp,color in [(0,'#4477AA'),(1,'#CC6677')]:
  s=next(s for s in sums if (s['H'],s['K'],s['W'])==shape and s['path']==('Sparse' if sp else 'Dense'))
  ev={int(k):v for k,v in s['eval_us'].items()};y=[ev[d]/ev[1] for d in range(1,7)]
  ax.plot(range(1,7),y,'o-',label=s['path'],color=color,lw=1.7,markersize=4)
  ratios=collections.defaultdict(list)
  for seed in [3030,3031,3032]:
   vals={d:gm([r['us'] for r in raw if (r['M'],r['K'],r['N'])==shape and r['seed']==seed and r['sparse']==sp and r['stage']==d and r['rep'] in [1,2]]) for d in range(1,7)}
   for d in range(1,7):ratios[d].append(vals[d]/vals[1])
  ax.fill_between(range(1,7),[min(ratios[d]) for d in range(1,7)],[max(ratios[d]) for d in range(1,7)],color=color,alpha=.13)
  d=s['chosen'];ax.scatter([d],[y[d-1]],marker='*',s=130,facecolor=color,edgecolor='white',zorder=5)
 ax.set_title(f'H={shape[0]//1024}k, K={shape[1]//1024}k, W={shape[2]}',fontsize=11)
 ax.set_xticks(range(1,7));ax.axhline(1,color='#999999',ls=':',lw=.8);ax.grid(axis='y',alpha=.2)
 ax.spines[['right','top']].set_visible(False);ax.set_xlabel('Pipeline depth k');ax.set_ylabel('Latency / latency at k=1')
axs[0,0].legend(frameon=False)
fig.suptitle('RTX 3090: independent pipeline-depth re-run',fontsize=14)
fig.text(.5,.015,'Stars: depth chosen on repeat 0. Curves: repeats 1–2; shading: range across 3 seeds. Lower is better.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(out/'depth-curves.png',dpi=180);fig.savefig(out/'depth-curves.pdf');plt.close(fig)
