"""Independent audit | B2 只读复核。python mechanism.py <实验根> <新目录>。"""
import os,sys,json,hashlib,csv
from pathlib import Path
import numpy as np
from decimal import Decimal
here=Path(__file__).parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
out=Path(sys.argv[2]) if len(sys.argv)>2 else here/'b2'
code=Path(os.environ.get('FEDSIM_CODE_B2', str(root.parent/'fl-wallclock_b2_2026-12-28'))); assets=Path(os.environ.get('FEDSIM_ASSETS_B2', str(root/'manuscript_assets_b2_v0.3_2026-12-28')))
assert not out.exists() and __debug__
sha={}
def read(f):
 b=f.read_bytes();sha[f.relative_to(root.parent).as_posix()]=hashlib.sha256(b).hexdigest();return b
def rows(f):return list(csv.DictReader(read(f).decode('utf-8-sig').splitlines()))
def close(a,b,tol=1e-10):assert abs(float(a)-float(b))<tol,(a,b)
for name,base in [('code_b2',code),('outputs',root)]:
 lines=read(assets/f'logs/sha256_{name}.txt').decode('utf-8-sig').splitlines()
 for line in lines:
  if not line.strip():continue
  val,key=line.split(maxsplit=1);f=base/key.lstrip('*').replace('\\','/');assert hashlib.sha256(read(f)).hexdigest()==val,f
 print(name,len(lines))
for f in (code/'data/FashionMNIST/raw').glob('*ubyte'):assert read(f)==read(root/f.relative_to(code))
y=np.frombuffer(read(root/'data/FashionMNIST/raw/train-labels-idx1-ubyte'),dtype=np.uint8,offset=8)
assert len(y)==60000
P=235146;grid=[1,.5,.25,.1,.05,.02,.01,.001]
def upload(q):return 4*P if q==1 else 8*round(P*q)
arms=['main','deadline_fixed001','deadline_randomfeasible'];modes=['main','fixed_postrank','random_feasible'];D={};slices=[];metrics=[]
ref={(v['arm'],int(v['seed'])):v for v in rows(assets/'b2_machine_per_run.csv')}
checks={(v['arm'],int(v['seed']),axis,int(v['endpoint'])):v for axis in 'RT' for v in rows(assets/f'b2_machine_fixed{axis}.csv')}
assert len(checks)==45 and len(ref)==9
for seed in range(3):
 rng=np.random.default_rng(seed);n=np.zeros(100,int)
 for label in range(10):
  ids=np.flatnonzero(y==label);rng.shuffle(ids);v=rng.dirichlet(np.full(100,.1))*len(ids);c=np.floor(v).astype(int);c[np.argsort(c-v)[:len(ids)-sum(c)]]+=1;n+=c
 rng=np.random.default_rng(seed+777);speed=rng.lognormal(0,.6,100);speed[:10]*=.1;bw=rng.lognormal(np.log(.65),.8,100)*1e6
 active=np.flatnonzero(n).tolist();proxy=int(np.minimum(n,64).sum());base_time=n*.000184/speed+4*P/bw
 def duration(i,q):return base_time[i]+upload(q)/bw[i]
 ratios={i:max((q for q in grid if duration(i,q)<=3+1e-9),default=0) for i in active};F=[i for i in active if ratios[i]]
 assert len(F)==[75,77,79][seed] and min(ratios[i] for i in F)==[.01,.02,.001][seed]
 for j,arm in enumerate(arms):
  f=(root/'results_v03'/f'v03_mech_{arm}_fmnist_a0.1_s{seed}_r400' if j else root/'results'/f'a3_fmnist_deadline_a0.1_s{seed}')
  cfg=json.loads(read(f/'config.json'));h=rows(f/'history.csv');assert len(h)==401 and [int(z['round']) for z in h]==list(range(401));w=np.array([float(z['wall_time_s']) for z in h]);acc=np.array([int(Decimal(z['test_acc'])*10**6) for z in h]);assert w[0]==0 and w[-1]>600 and min(np.diff(w))>0
  if j==0:
   original=cfg;init=h[0];assert cfg['seed']==seed and cfg['rounds']==400 and cfg['time_budget']==3 and cfg['num_threads']==4 and cfg['eval_every']==1
  else:
   assert init==h[0] and cfg['eval_rng_neutral']==0 and cfg['ablation']==modes[j] and (j!=1 or cfg['ablation_q']==.001)
   assert {k for k in set(original)|set(cfg) if original.get(k)!=cfg.get(k)}=={'out_name','out_dir','ablation','ablation_q','eval_rng_neutral'}
   sel=[json.loads(line) for line in read(f/'selection.jsonl').splitlines()];assert len(sel)==400
   rng=np.random.default_rng(seed+90210);seen=set();clock=0.;peak=0.
  for r,row in enumerate(h[1:],1):
   assert int(row['feasible_n'])==len(F) and int(row['n_selected'])==10 and int(row['fallback'])==float(row['over_budget_s'])==0 and float(row['round_time_s'])<=3 and int(row['bytes_down'])==40*P
   if not j:continue
   z=sel[r-1];ids=z['train_order'];assert z['round']==r and z['feasible_ids']==F and z['active_ids']==active and len(set(ids))==len(ids)==10 and set(ids)<=set(F) and not z['fallback']
   assert z['proxy_samples']==proxy and z['proxy_batches']==len(active) and z['active_samples']==60000 and z['feasible_samples']==sum(n[F]) and z['selected_samples']==sum(n[ids]);close(z['feasible_sample_frac'],sum(n[F])/60000)
   assert all(int(z['n_i'][str(i)])==n[i] for i in active)
   if j==2:
    draw=np.array(F)[rng.choice(len(F),10,replace=False)].tolist();assert z['draw_order']==draw and ids==sorted(draw)
   else:assert z['draw_order'] is None
   for i in F:
    assert z['qmax'][str(i)]==ratios[i];close(z['denominator_s'][str(i)],duration(i,ratios[i]),1e-12)
   q=[.001 if j==1 else ratios[i] for i in ids];dt=max(duration(i,b) for i,b in zip(ids,q));assert dt<=3+1e-9;clock+=dt;peak=max(peak,dt)
   for i,b in zip(ids,q):
    k=str(i);assert z['actual_q'][k]==b and z['up_bytes'][k]==upload(b) and z['down_bytes'][k]==P*4;close(z['predicted_round_s_unrounded'][k],duration(i,b),1e-12)
   close(z['round_time_s_unrounded'],dt);close(z['wall_time_s_unrounded'],clock);close(row['round_time_s'],dt,.00005001);close(w[r],clock,.00005001);close(row['avg_keep'],np.mean(q),.00000051);assert int(row['bytes_up'])==sum(map(upload,q))
   seen.update(ids);assert sorted(seen)==z['cum_unique_selected'] and len(seen)==z['cum_unique_selected_n'];close(z['cum_unique_sample_coverage'],n[list(seen)].sum()/60000)
  if j:
   summary=json.loads(read(f/'selection_summary.json'));assert summary['proxy_batches_total']==400*len(active) and summary['proxy_samples_total']==400*proxy and summary['real_proxy_overhead_s'] is None
   assert summary['cum_unique_selected_n']==len(seen);close(summary['cum_unique_sample_coverage'],sum(n[list(seen)])/60000)
  v=dict(arm=arm,seed=seed,feasible=len(F),n_unique=len(seen) if j else None,coverage=float(sum(n[list(seen)])/60000) if j else None,proxy_samples=proxy,peak=float(peak) if j else None)
  for axis,points in [('R',[100,200,400]),('T',[300,600])]:
   for point in points:
    r=point if axis=='R' else int(w.searchsorted(point,'right')-1);part=h[1:r+1];up=sum(int(k['bytes_up']) for k in part);down=sum(int(k['bytes_down']) for k in part);keep=np.mean([float(k['avg_keep']) for k in part]);stat=checks[arm,seed,axis,point]
    for key,value in dict(rounds=r,cum_up_bytes=up,cum_down_bytes=down,full_dense_ratio=up/down,mean_avg_keep=keep,violations=0,fallbacks=0,n_selected_total=10*r,feasible_n_mean=len(F)).items():close(stat[key],value)
    slices.append(dict(arm=arm,seed=seed,axis=axis,point=point,round=r,time=w[r],acc=acc[r]/1e6,up=up,down=down,keep=keep,dense_ratio=up/down))
    if axis=='R':v.update({f'wall_R{r}':w[r],f'last{r}':acc[r]/1e6})
    else:v.update({f'step{point}':acc[r]/1e6,f'best{point}':max(acc[:r+1])/1e6,f'rounds_done{point}':r})
    if axis=='R' and r==400:v.update(cum_up_R400=up,cum_down_R400=down,mean_avg_keep=keep,full_dense_ratio_R400=up/down,last=acc[r]/1e6)
  for key,val in v.items():
   if key in ref[arm,seed] and key!='arm':close(val,ref[arm,seed][key])
  D[j,seed]=v
for key in ['step300','step600','best300','best600','last100','last200','last400','wall_R100','wall_R200','wall_R400','cum_up_R400','mean_avg_keep','full_dense_ratio_R400','rounds_done300','rounds_done600']:
 for j,arm in enumerate(arms):
  x=np.array([D[j,s][key] for s in range(3)],float);d=x-[D[0,s][key] for s in range(3)];metrics.append(dict(metric=key,arm=arm,values=x.tolist(),mean=x.mean(),sd=x.std(ddof=1),paired=d.tolist(),gap=d.mean(),gap_sd=d.std(ddof=1),wtl=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())]));print(key,j,x,x.mean(),d.mean(),d.std(ddof=1))
out.mkdir(parents=True)
for name,items in [('metrics',metrics),('runs',list(D.values())),('sources',sha),('slices',slices)]: (out/(name+'.json')).write_text(json.dumps(items,indent=2,ensure_ascii=False),encoding='utf8')
