from pathlib import Path
import json,os,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import numpy as np
out=Path(os.environ['FIGURE_OUT']); data=json.loads(Path('metrics.json').read_bytes())
M=['main','deadline_fixed001','deadline_randomfeasible'];N=['DeadlineFed','Fixed upload','Random feasible'];C=['#33465C','#BC4F10','#007D76'];shapes=['o','^','s']
get=lambda m,i:next(x for x in data if x['arm']==M[i] and x['metric']==m)
mpl.rcParams.update({'font.size':8.3,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#98A4B3','axes.linewidth':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,'text.color':'#19344C','xtick.color':'#19344C','ytick.color':'#19344C','axes.labelcolor':'#19344C'})
f=plt.figure(figsize=(6.55,3.2));g=f.add_gridspec(1,2,width_ratios=[1.06,1],wspace=.40,left=.10,right=.985,bottom=.32,top=.83);a=f.add_subplot(g[0]);sub=g[1].subgridspec(1,2,width_ratios=[.18,.82],wspace=.08);b=f.add_subplot(sub[0]);c=f.add_subplot(sub[1],sharey=b)
for ax in [a,b,c]:ax.grid(axis='y',color='#DDE4E7',lw=.55)
a.axhline(0,color='#687886',lw=.8);a.set(ylim=(-11.8,5.6),xlim=(-.48,3.48),xticks=[0,1,2,3],xticklabels=['300','600','300','600'],yticks=[-10,-5,0,5],ylabel='Accuracy gap (percentage points)')
values=[['variant','seed','gap300_pp','gap600_pp','upload_MB','wall400_s']]
for i in range(3):
 for s in range(3):
  x=get('cum_up_R400',i)['values'][s]/1e6;y=get('wall_R400',i)['values'][s];ax=b if i==1 else c
  ax.scatter(x,y,s=31,marker=shapes[s],color=C[i],edgecolor='white',linewidth=.55,zorder=3)
  values.append([N[i],s,100*get('step300',i)['paired'][s],100*get('step600',i)['paired'][s],x,y])
 if i:
  for t,key in enumerate(['step300','step600']):
   row=get(key,i);j=2*(i-1)+t
   a.hlines(100*row['gap'],j-.34,j+.34,color=C[i],lw=1.3,alpha=.68)
   for s in range(3):a.scatter(j+.19*(s-1),100*row['paired'][s],color=C[i],s=28,marker=shapes[s],edgecolor='white',linewidth=.45,zorder=4)
  a.text(.25 if i==1 else .75,-.21,N[i],ha='center',color=C[i],transform=a.transAxes,fontsize=8)
a.axvline(1.5,color='#CBD3DC',lw=.6);a.set_xlabel('Modeled time (s)',labelpad=19)
b.set(ylim=(875,1195),yticks=[900,975,1050,1125],xlim=(0,15),xticks=[7.52],xticklabels=['7.52'],ylabel='Time to round 400 (s)');c.set(xlim=(2680,3265),xticks=[2750,2950,3150]);c.spines['left'].set_visible(False);c.tick_params(axis='y',left=False,labelleft=False);c.set_xlabel('Cumulative upload (MB)',labelpad=4);c.xaxis.set_label_coords(.37,-.205)
for ax,x in [(b,1),(c,0)]:ax.plot(x,0,marker=[(-.5,-1),(.5,1)],markersize=7,linestyle='none',mec='#667788',mew=.8,clip_on=False,transform=ax.transAxes)
f.text(.10,.91,'(a)  Latest checkpoint vs. DeadlineFed',weight='bold',fontsize=8.5);f.text(.595,.91,'(b)  Cost of 400 rounds',weight='bold',fontsize=8.5)
h=[Line2D([],[],marker=shapes[s],ls='',ms=4.8,color='#415469',label='Seed '+str(s)) for s in range(3)]+[Line2D([],[],color=C[i],lw=2.2,label=N[i]) for i in range(3)]
f.legend(handles=h,ncol=6,loc='lower center',frameon=False,handlelength=1,handletextpad=.36,columnspacing=1.05,fontsize=7.8)
for ext in ['.png','.pdf']:f.savefig(out.with_suffix(ext),dpi=360,bbox_inches='tight',pad_inches=.05)
with out.with_name('values.csv').open('w',newline='',encoding='utf8') as fp:csv.writer(fp).writerows(values)
