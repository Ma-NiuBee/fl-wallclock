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

old=json.loads(Path('old.json').read_bytes());f,axs=plt.subplots(1,2,figsize=(6.55,3.15));f.subplots_adjust(left=.1,bottom=.28,right=.98,top=.88,wspace=.18)
x=np.arange(5);names=['Last / step','Best / step','Best / best'];colors=[C[4],C[5],C[2]];out=[['alpha','T','rule','tau','lo','hi','old']]
for j,(ax,a) in enumerate(zip(axs,A)):
 label(ax,j,rf'FashionMNIST  /  $\alpha={a}$');ax.axhline(0,color='#87929A',lw=.8);ax.grid(axis='y',color='#E5E8EB',lw=.5)
 for i,rule in enumerate(['LS','BS','BB']):
  rows=[r for r in arr if r['rule']==rule and r['alpha']==a];xx=x+.21*(i-1)
  y,lo,hi=np.array([[r[k] for r in rows] for k in ['tau','lo','hi']]);prev=np.array([r['tau'] for r in old if r['rule']==rule and r['alpha']==a]);idx=prev!=y
  ax.vlines(xx,lo,hi,lw=1,color=colors[i],alpha=.76);ax.scatter(xx,y,s=23,marker=['o','s','^'][i],c=colors[i],zorder=4,label=names[i]);ax.scatter(xx[idx],prev[idx],marker=['o','s','^'][i],s=22,facecolors='white',edgecolors=colors[i],lw=.9,zorder=3)
  out.extend([a,t,rule,v,l,h,o] for t,v,l,h,o in zip(T,y,lo,hi,prev))
 ax.set(xticks=x,xticklabels=T,xlim=(-.55,4.55),ylim=(-1.12,1.08),yticks=[-1,-.5,0,.5,1],xlabel='Modeled time (s)')
 if j:ax.tick_params(labelleft=False)
 else:ax.set_ylabel(r'Kendall $\tau_b$')
h,l=axs[0].get_legend_handles_labels();h.append(Line2D([],[],marker='o',color='#405665',markerfacecolor='white',ls='',ms=5));f.legend(h,l+['Original cap (if different)'],loc='lower center',frameon=False,ncol=4,handletextpad=.1,columnspacing=1.1,fontsize=8.2);export(out);save(f)
