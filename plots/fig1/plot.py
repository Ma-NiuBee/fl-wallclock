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

f,axs=panels(4.5);out=[['alpha','axis','method','x','mean','sd']]
for j,a in enumerate(A):
 for col,ax in enumerate(axs[j]):
  x=np.arange(0,2401,10) if col else np.arange(401);kind='time' if col else 'round'
  label(ax,2*j+col,rf'$\alpha={a}$  /  '+('modeled seconds' if col else 'rounds'))
  for i,m in enumerate(M[:5]):
   z=series('fmnist',a,m,x if col else None);y=z.mean(0);s=z.std(0,ddof=1)
   out.extend([a,kind,m,t,v,e] for t,v,e in zip(x,y,s))
   ax.fill_between(x,y-s,y+s,step='post',color=C[i],alpha=.075,lw=0)
   ax.step(x,y,where='post',color=C[i],lw=.95 if i==4 else .62,marker=mark[i],ms=2.8,markevery=(i*6+5,41))
  if not col:ax.axvline(100,ls='--',color='#56616B',lw=.8);ax.set_ylabel('Test accuracy')
  ax.set(xlim=(0,x[-1]),ylim=(0,.94),xticks=[0,600,1200,1800,2400] if col else [0,100,200,300,400],yticks=[0,.2,.4,.6,.8]);ax.set_xlabel('Modeled time (s)' if col else 'Round') if j else None
legend(f,5);export(out);save(f)
