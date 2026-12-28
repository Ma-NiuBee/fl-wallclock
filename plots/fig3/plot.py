from pathlib import Path
import json,os,csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(os.environ['FIGURE_OUT'])
arr=json.loads(Path('data.json').read_bytes())
M=['fedavg','fedprox','stc','poc','deadline','oort'];N=['FedAvg','FedProx','STC','PoC','DeadlineFed','Adapted Oort']
C=['#526578','#BA7600','#008467','#AA578C','#0066A4','#C84313'];mark=['o','s','^','v','D','P'];A=['0.1','0.5'];T=[300,600,1200,1800,2400]
mpl.rcParams.update({'font.size':8.7,'axes.titlesize':9.2,'axes.titleweight':'bold','axes.titlepad':7,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6,'axes.edgecolor':'#8697A2','xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelcolor':'#172F40','text.color':'#172F40','xtick.color':'#172F40','ytick.color':'#172F40','pdf.fonttype':42,'axes.axisbelow':True,'lines.solid_capstyle':'round'})
def panels(h):
 f,axes=plt.subplots(2,2,figsize=(6.55,h));f.subplots_adjust(left=.1,bottom=.15,right=.98,top=.93,wspace=.26,hspace=.46)
 for ax in axes.flat:ax.grid(axis='y',color='#DDE4E7',lw=.55)
 return f,axes
def label(ax,i,name):ax.set_title('('+ 'abcd'[i]+')  '+name,loc='left')
def legend(f,n):
 f.legend([Line2D([],[],ls='',marker=mark[i],color=C[i],ms=4.8) for i in range(n)],N[:n],frameon=False,ncol=n,loc='lower center',columnspacing=1.1,handletextpad=.22,handlelength=1,fontsize=8.3)
def save(f):
 for ext in ['.pdf','.png']:f.savefig(OUT.with_suffix(ext),dpi=360,bbox_inches='tight',pad_inches=.05)
 plt.close(f)
def series(d,a,m,t):
 rows=[arr[k] for k in sorted(arr) if d in k and '_a'+a+'_' in k and m in k];assert len(rows)==5
 if t is None:return np.array([y[:401] for w,y in rows])/1e6
 assert min(w[-1] for w,y in rows)>max(t)
 return np.array([np.array(y)[np.searchsorted(w,t,'right')-1] for w,y in rows])/1e6
def export(rows):
 with OUT.with_name('values.csv').open('w',newline='',encoding='utf8') as fp:csv.writer(fp).writerows(rows)

f,axs=panels(4.9);f.subplots_adjust(wspace=.32,hspace=.6,bottom=.18);x=np.array([1.5,2,3,4,5]);env=['bw0','default','bw15','slow0','slow20'];export([['setting','method','seed','end_time','end_accuracy','step300','step600']]+arr)
for i,ax in enumerate(axs.flat):
 label(ax,i,['Time to finish 400 rounds','Accuracy at round 400','Time to finish 200 rounds','Accuracy at 300 seconds'][i]);ax.set_ylabel(['Modeled time (s)','Test accuracy'][i%2]);k=[3,4,3,5][i]
 if i<2:
  z=np.array([[r[k] for r in arr if r[0]=='tau'+str(t)] for t in [1.5,2,3,4,5]])
  ax.errorbar(x,z.mean(1),yerr=z.std(1,ddof=1),fmt='D',ms=4,capsize=2,color=C[4],lw=.9);ax.set(xticks=x,xticklabels=['1.5','2','3','4','5'],xlabel='Round deadline (s)',xlim=(1.15,5.25));
 else:
  for j,m in enumerate(M[:5]):
   z=np.array([[r[k] for r in arr if r[0]==e and r[1]==m] for e in env]);ax.errorbar(np.arange(5)+.158*(j-2),z.mean(1),yerr=z.std(1,ddof=1),fmt=mark[j],ms=3.6,capsize=1.25,color=C[j],lw=.8)
  ax.set(xticks=range(5),xticklabels=['BW 0','Base','BW 1.5','Slow 0','Slow .2'],xlim=(-.55,4.55));ax.tick_params(axis='x',labelsize=7.6)
legend(f,5);save(f)
