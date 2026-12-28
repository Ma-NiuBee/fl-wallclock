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

f,axs=panels(4.7);out=[['dataset','alpha','method','T','mean','sd']]
for k,ax in enumerate(axs.flat):
 d=['fmnist','cifar'][k//2];a=A[k%2];label(ax,k,('FashionMNIST' if k<2 else 'CIFAR-10')+rf'  /  $\alpha={a}$');
 for i,m in enumerate(M):
  z=series(d,a,m,T);y=z.mean(0);s=z.std(0,ddof=1);out.extend([d,a,m,t,v,e] for t,v,e in zip(T,y,s))
  ax.errorbar(np.arange(5)+.135*(i-2.5),y,yerr=s,fmt=mark[i],ms=3.7,color=C[i],lw=.9,capsize=1.1)
 ax.set(xticks=range(5),xticklabels=T,xlim=(-.55,4.55));
 if k%2==0:ax.set_ylabel('Test accuracy')
 if k>1:ax.set_xlabel('Modeled time (s)')
for row in axs:
 for ax in row:ax.set_ylim(min(q.get_ylim()[0] for q in row),max(q.get_ylim()[1] for q in row))
legend(f,6);export(out);save(f)
