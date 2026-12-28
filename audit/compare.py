"""Independent audit | 核对原上限、共同覆盖和 Silicon 外部汇总，不读取训练状态。"""
from pathlib import Path
import csv,json,itertools
import numpy as np
from scipy.stats import binomtest
base=Path(__file__).parent
old,new=base/'legacy',base/'rebuilt'
def load(f,k):return json.loads((f/(k+'.json')).read_bytes())
def keys(d,a,m):
 return [k for k in sorted(raw) if ('fmnist' if d[0]=='F' else 'cifar') in k and '_a'+a+'_' in k and m in k]
raw=load(new,'by_seed');before=load(old,'by_seed');runs=load(new,'run_map')
assert raw.keys()==before.keys() and sum(r['prefix_fields'] for r in runs.values())==66165
assert (old/'indices.npy').read_bytes()==(new/'indices.npy').read_bytes()
assert load(old,'a4')==load(new,'a4')
for k in raw:
 for key in ['round_last_best_micro','first_s']:assert raw[k][key]==before[k][key]
 for t in ['300','600']:assert raw[k]['step_best_micro'][t]==before[k]['step_best_micro'][t]
assert sum(t>2400 for v in raw.values() for t in v['first_s'].values())==7
series=[load(f,'series') for f in (old,new)]
ranks=[load(f,'rank_audit') for f in (old,new)]
res={};issues=[];diff=[];ties=[]
# 仅回归历史差异，不作为制表输入。
legacy_inputs=sorted((base/'legacy_silicon').glob('*.csv'))
assert len(legacy_inputs)==7
for file in legacy_inputs:
 name=file.stem[7:].replace('_before_after','');count=0
 for row in csv.DictReader(file.open(encoding='utf-8-sig')):
  a=row['alpha'];t=row.get('T',row.get('budget'));d=row.get('dataset','FMNIST');m=row.get('strategy',row.get('baseline','oort'))
  if name=='final_wall_900':
   k=next(k for k in runs if runs[k]['source'].endswith(row['run']));v=raw[k]
   assert runs[k]['cap']==int(row['rounds']) and v['end']==float(row['final_wall']) and abs(v['step_best_micro']['2400'][0]/1e6-float(row['acc_2400']))<1e-8 and abs(series[1][k][1][-1]/1e6-float(row['final_acc']))<1e-8
  elif t in ['final','final_R400']:continue # 混合不同轮数终点，不作主比较
  else:
   for j,side in enumerate(['before','after']):
    z=[before,raw][j]
    if name=='tau':
     r=next(r for r in ranks[j] if r['rule']=='BS' and r['alpha']==a and r['T']==int(t))
     assert abs(float(row['tau_'+side])-r['tau'])<.000051 and abs(float(row['p_'+side])-r['auto'])<.000051
     ci=list(map(float,row['ci_'+side].strip('[]').split(',')))
     if not np.allclose(ci,[r['lo'],r['hi']]):issues.append([side,a,t,ci,[r['lo'],r['hi']],r['full']])
     continue
    def vals(m):
     ks=keys(d,a,m);assert len(ks)==5
     if name=='ttt':return np.array([z[k]['first_s'][row['target']] for k in ks])
     return np.array([z[k]['step_best_micro'][t][int(name=='best_at_T')] for k in ks])/1e6
    x=vals(m)
    if name=='table2':assert int(row['cens_'+side])==sum(z[k]['end']<int(t) for k in keys(d,a,m))
    if name=='ttt':assert int(row['reach_'+side])==5
    if name in ['table3','oort_minus_deadline']:
     x=x-vals('deadline');pos=sum(x>0);n=sum(x!=0);assert f'({pos}/5)' in row[side]
     if name=='table3' and abs(binomtest(pos,n).pvalue-float(row['p_'+side]))>.000051:
      assert n<5
      ties.append([side,d,a,m,t,int(pos),int(5-n),int(n-pos),float(row['p_'+side]),binomtest(pos,n).pvalue])
    assert np.max(abs(np.array([x.mean(),x.std(ddof=1)])-np.array(list(map(float,row[side].split()[0].split('±'))))))<.00005001,(row,x)
  count+=1
 res[name]=count
for phase,rs in zip(['legacy','covered'],ranks):
 for r in rs:
  if not np.allclose([r['lo'],r['hi']],r['full']):diff.append([phase,r['alpha'],r['T'],r['rule'],[r['lo'],r['hi']],r['full']])
checks=dict(sign_p_differences=ties,rows_checked=res,excluded='final, final_R400',ci_differences_vs_silicon=issues,mc_vs_exhaustive=diff,first_hits_equal=240,after_2400=7,minimum_end=min(v['end'] for v in raw.values()))
print(checks)
(new/'crosscheck.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
with (new/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['dataset','alpha','T','method','rule','old_mean','new_mean','old_gap','new_gap','old_wins','new_wins','sign_change'])
 for d,a,t,m,i in itertools.product('FC',['0.1','0.5'],['300','600','1200','1800','2400'],['fedavg','fedprox','stc','poc','deadline','oort'],range(2)):
  def get(m):return np.array([[z[k]['step_best_micro'][t][i] for k in keys(d,a,m)] for z in [before,raw]])
  x=get(m);g=x-get('deadline');s=g.sum(1);w.writerow([d,a,t,m,['step','best'][i],*(x.mean(1)/1e6),*(g.mean(1)/1e6),*(g>0).sum(1),s[0]*s[1]<0])
  if m=='oort' and (not i or t in ['1200','2400']):print(d,a,t,i,x[1].mean()/1e6,g[1].mean()/1e6,g[1].std(ddof=1)/1e6,(g[1]>0).sum(),g[1]/1e6)
