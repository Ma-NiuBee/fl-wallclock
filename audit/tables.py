"""从共同覆盖版审计结果生成主表 1–5、排名审计和补表。"""
from pathlib import Path
import json,statistics as st
here=Path(__file__).parent; src=here/'rebuilt';dest=here.parent/'tex'/'tables';dest.mkdir(exist_ok=True)
rows={p[0]:[x.strip('|').split('|') for x in p.splitlines() if x.startswith('|')][2:] for p in (src/'evidence.md').read_text(encoding='utf8').split('## ')[1:]}; raw=json.loads((src/'by_seed.json').read_text())
M=['fedavg','fedprox','stc','poc','deadline','oort'];names=dict(zip(M,['FedAvg','FedProx','STC','PoC','DeadlineFed','Adapted Oort']));A=['0.1','0.5'];D={'F':'FashionMNIST','C':'CIFAR-10'};T=['300','600','1200','2400']
def write(k,txt): (dest/(k+'.tex')).write_text(txt+'\n',encoding='utf8')
def box(title,label,body):
 env='rankaudit' if label=='rankaudit' else 'table'
 return '\\begin{'+env+'}[htbp]\\centering\\small\n\\setlength{\\tabcolsep}{4pt}\n\\caption{'+title+'}\\label{tab:'+label+'}\n'+body+'\n\\end{'+env+'}\n' 
def grid(head,data,align=None):
 ret=['\\begin{tabular}{'+(align or 'l'+'r'*(len(head)-1))+'}\\toprule',' & '.join(head)+r' \\ \midrule'];
 for row in data:
  if isinstance(row,str):ret.append('\\multicolumn{'+str(len(head))+'}{l}{\\textit{'+row+'}}\\\\');continue
  assert len(row)==len(head);ret.append(' & '.join(row)+r' \\')
 return '\n'.join(ret+['\\bottomrule\\end{tabular}'])
def pm(s,sign=False,digits=4):
 m,sd=s.split('±');return '$'+format(float(m),('+' if sign else '')+f'.{digits}f')+r'{\scriptstyle\,\pm\,}'+format(float(sd),f'.{digits}f')+'$'
blocks=[]
for metric in ['best','last']:
 blocks.append(('(a) Highest through round ' if metric=='best' else '(b) Actual checkpoint at round ')+'$R$')
 for a,m,b,*v in rows['B']:
  if b==metric:blocks.append([a,names[m]]+[pm(x) for x in v])
write('rounds',box('FashionMNIST, original five methods. Mean and sample standard deviation over five paired seeds. Each maximum is taken within a seed.','roundbudget',grid(['$\\alpha$','Method','50','100','200','400'],blocks)))
for k,b in [('wall',4),('best',5)]:
 items=[]
 for d in D:
  items.append(D[d]);
  for a in A:
   for m in M:
    z=[r for r in rows['E'] if r[0]==d and r[1]==a and r[3]==m and r[2] in T];assert len(z)==4
    items.append([a,names[m]]+[pm(r[b])+('$^{['+r[6]+']}$' if int(r[6]) else '') for r in z])
 cap=('Accuracy at the last checkpoint completed by each time budget.' if b==4 else r'Highest test accuracy observed by each time budget, computed separately within each seed.')+' All 120 trajectories extend past 2400 modeled seconds. Entries are means and sample standard deviations across five seeds.'
 write(k,box(cap,'wallclock' if b==4 else 'besttime',grid(['$\\alpha$','Method']+[t+' s' for t in T],items)))
items=[]
for a,t,bs,ci,n,pa,pe,ls,bb,lb in rows['C']:items.append([a,t,'$'+bs+'$','$'+ci+'$',pe,'$'+ls+'$','$'+bb+'$'])
write('ranks',box(r'FashionMNIST, $R=100$. B/S: best versus step; L/S: last versus step; B/B: best versus best. The paired percentile interval and the separate two-sided label-permutation fraction apply to B/S. All 10,000 draws were valid in each cell. The enumeration retains tied values.','rankaudit',grid(['$\\alpha$','Seconds','B/S','95\\% interval',r'\shortstack{Permutation\\fraction}','L/S','B/B'],items)))
items=[]
for d in D:
 items.append(D[d]);
 for a in A:
  for m in M:
   if m=='deadline':continue
   z=[r for r in rows['F'] if r[0]==d and r[1]==a and r[3]==m and r[2] in T];assert len(z)==4
   items.append([a,names[m]]+[pm(r[4],True)+' ('+r[5].split('/')[0]+')' for r in z])
write('paired',box(r'Paired step accuracy, comparator minus DeadlineFed. Mean, sample standard deviation and positive seed count (out of five). Coverage follows Table~\ref{tab:wallclock}; signs use unrounded values. STC on FashionMNIST at $\alpha=0.5$, 2400 s, had three wins, one tie and one loss.','paired',r'\setlength{\tabcolsep}{2.8pt}\footnotesize '+grid(['$\\alpha$','Method']+[t+' s' for t in T],items)))
items=[]
for d in D:
 items.append(D[d]);
 for m in M:
  line=[names[m]]
  for a in A:
   g=[v['first_s'] for k,v in raw.items() if ('fmnist' if d=='F' else 'cifar') in k and '_a'+a in k and m in k]; assert len(g)==5
   for j in sorted(g[0]):
    x=[v[j] for v in g];line.append(f'${st.mean(x):.1f}\\pm{st.stdev(x):.1f}$')
  items.append(line)
vals=[[d,a,x,names[m],f'{float(z):.2f}',f'{float(stc):.2f}'] for d,a,x,_,m,_,z,stc,_ in rows['D']]
write('ttt',box(r'First-passage time in modeled seconds over the full log (mean $\pm$ sample standard deviation, $n=5$). Low/high targets are 0.80/0.85 for FashionMNIST (F) and 0.25/0.30 for CIFAR-10 (C). The lower panel divides comparator means by the DeadlineFed mean before rounding.','ttt',grid(['Method','0.1 low','0.1 high','0.5 low','0.5 high'],items)+'\\par\\medskip\n'+grid(['Set','$\\alpha$','Target','Fastest comparator','Fastest/D','STC/D'],vals)))
items=[]
for mode,m,w,y,x,n,z,u in rows['G']:
 title={'bw0':'BW 0','bw15':'BW 1.5','slow0':'Slow 0','slow20':'Slow 0.2','default':'Default'}.get(mode,mode.replace('tau',r'$\tau=$'))
 items.append([title,names[m],pm(w,False,1),pm(y),pm(x),pm(z)+('$^{['+u+']}$' if int(u) else '')])
write('sweep',box(r'FashionMNIST, $\alpha=0.1$, three seeds. First 25 rows: 200 rounds with bandwidth dispersion (BW) or slow fraction (Slow) varied separately from the default (0.8, 0.1). Last five: 400-round deadline sweep. Means and sample standard deviations; brackets count early stops. The 600 s column mixes carried-forward and ongoing runs. Use the fully covered 300 s column for environment comparisons.','sweep',grid(['Setting','Method','End (s)','End accuracy','Step 300 s',r'\shortstack{Step 600 s\\under round cap}'],items)))
