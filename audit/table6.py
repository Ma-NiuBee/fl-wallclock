"""Independent audit | 按已复核的逐种子结果生成表 6。"""
from pathlib import Path
import json
here=Path(__file__).parent
rows=json.loads((here/'b2/metrics.json').read_bytes())
labels={'main':'DeadlineFed','deadline_fixed001':'Fixed upload','deadline_randomfeasible':'Random feasible'}
lines=[r'''\begin{table}[htbp]\centering\small
\caption{Policy variants on FashionMNIST ($\alpha=0.1$). The same three seeds are used throughout. Differences subtract DeadlineFed within each seed. W/T/L counts positive, zero and negative accuracy differences. All runs extend beyond 600 modeled seconds. Dispersion is the sample standard deviation.}\label{tab:mechanism}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrr}\toprule
Readout & Policy & Seed 0/1/2 & Mean $\pm$ SD & Difference $\pm$ SD & W/T/L \\''']
for key,name in [('step300','Step 300'),('step600','Step 600'),('best300','Best 300'),('best600','Best 600'),('last400','Last 400')]:
 lines.append(r'\midrule')
 for r in rows:
  if r['metric']!=key:continue
  main=r['arm']=='main';raw='/'.join(f'{v:.4f}'[1:] for v in r['values']);delta='---' if main else f"${r['gap']:+.4f}\\pm {r['gap_sd']:.4f}$"
  lines.append(' & '.join([name if main else '',labels[r['arm']],raw,f"${r['mean']:.4f}\\pm {r['sd']:.4f}$",delta,'---' if main else '/'.join(map(str,r['wtl']))])+r' \\')
lines.append(r'''\bottomrule\end{tabular}\par\medskip
\begin{tabular}{lrrrrr}\toprule
 & \multicolumn{3}{c}{Time to round (s)} & \multicolumn{2}{c}{At round 400} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Policy & 100 & 200 & 400 & Up (MB) & Mean $q$ \\ \midrule''')
for a in labels:
 vals=[labels[a]]
 for k in ['wall_R100','wall_R200','wall_R400','cum_up_R400','mean_avg_keep']:
  r=next(r for r in rows if r['arm']==a and r['metric']==k)
  if k.startswith('wall'):vals.append(f"${r['mean']:.1f}\\pm {r['sd']:.1f}$")
  elif k.startswith('cum'):vals.append(f"{r['mean']/1e6:.2f}")
  else:vals.append(f"{r['mean']:.4f}")
 lines.append(' & '.join(vals)+r' \\')
lines.append(r'''\bottomrule\end{tabular}
\par\smallskip\begin{minipage}{0.96\linewidth}\footnotesize
Step and best use modeled seconds; last uses the checkpoint at round 400. Seed scores omit the leading zero. Up is the mean cumulative upload in decimal MB. Mean $q$ weights each client participation equally. Each run downloaded 3762.336 MB over 400 rounds.
\end{minipage}\end{table}''')
(here.parent/'tex/tables/mechanism.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
