"""Independent audit | B1 双版本只读复核；不做训练。Python 3.10+，NumPy、SciPy。"""
from pathlib import Path
from decimal import Decimal
import sys,csv,json,hashlib,itertools,math,pickletools
import numpy as np
from scipy.stats import kendalltau,binomtest
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent/'rebuilt'
legacy='--legacy' in sys.argv[3:]
out.mkdir(parents=True,exist_ok=False)
runmap={};ranks=[];a4raw=[];series={}
M=['fedavg','fedprox','stc','poc','deadline','oort']; A=['0.1','0.5']; S=range(5); T=[300,600,1200,1800,2400]; R=[50,100,200,400]
manifest={}; data={}; notes=['# '+('原上限敏感性' if legacy else 'B1 共同覆盖')+'｜只读复算底稿','Independent audit · 2026-12-28','F = FashionMNIST，C = CIFAR-10。表内方法按英文简称；D = DeadlineFed，O = adapted Oort。时间为模型秒。差始终为比较方减 D。± 为样本标准差。']
def table(title,header,rows):
 notes.extend(['## '+title,'|'+header+'|\n|'+'---|'*(1+header.count('|'))+'\n'+'\n'.join('|'+'|'.join(map(str,r))+'|' for r in rows)])
def fetch(path):
 f=root/path; raw=f.read_bytes(); manifest[str(path).replace('\\','/')]=hashlib.sha256(raw).hexdigest();return raw

def read(key,sub='results',file='history.csv'):
 return list(csv.DictReader(fetch(f'{sub}/{key}/{file}').decode('utf-8-sig').splitlines()))
def hist(key,folder='results'):
 cfg=json.loads(fetch(f'{folder}/{key}/config.json'));rows=read(key,folder);assert len(rows)==cfg['rounds']+1 and [int(r['round']) for r in rows]==list(range(len(rows))) and cfg['eval_every']==1
 w=np.array([float(r['wall_time_s']) for r in rows]); assert w[0]==0 and (np.diff(w)>0).all()
 y=np.array([int(Decimal(r['test_acc'])*1000000) for r in rows]);assert np.all((y>=0)&(y<=1000000))
 return w,y,rows,cfg

def key(d,a,m,s):
 base=('oort_fmnist' if m=='oort' else 'a3_fmnist_'+m) if d=='F' else ('cifar_e3_oort' if m=='oort' else 'cifar_e1_'+m)
 return f'{base}_a{a}_s{s}'
def arr(d,a,m):return [data[d,a,m,s] for s in S]
def fmt(x,k=10):return f'{np.mean(x):.{k}f}±{np.std(x,ddof=1):.{k}f}'
def step(run,t,best=False):
 w,y=run[:2];i=w.searchsorted(t,side='right');return max(y[:i]) if best else y[i-1]
def endpt(d,a,m,t,b=False):return np.array([step(z,t,b) for z in arr(d,a,m)])
def dif(x):
 pos=int((x>0).sum());neg=int((x<0).sum());n=pos+neg
 return [fmt(x/1e6),f'{pos}/{len(x)-n}/{neg}',f'{binomtest(pos,n).pvalue:.4f}' if n else 'NA']
summary=[]; pairs=[]; rtab=[];ttt=[];raw={};coverage=[];fb={}
def fallback(k,h):
 w,y,r,c=h;rr=r[1:];assert all(int(v['fallback'])==0 and int(v['n_selected'])==min(int(v['feasible_n']),10) and float(v['over_budget_s'])==0 and float(v['round_time_s'])<=c['time_budget'] for v in rr);fb[k]=[len(rr),max(float(v['round_time_s']) for v in rr)]
for d,a in itertools.product('FC',A):
 for m in M:
  for s in S:
   k=key(d,a,m,s);old=hist(k);h=old;name=k;cap=old[3]['rounds']
   assert cap==(400 if d=='F' else {'deadline':900,'oort':109}.get(m,200))
   if not legacy and old[0][-1]<=2400:
    assert d=='F' and (m=='deadline' or (m,a,s)==('oort','0.1',1))
    cap=900 if m=='deadline' else 480;name=f'v03_{k}_r{cap}';h=hist(name,'results_v03')
    assert len(old[2])==401 and old[2]==h[2][:401] and all(len(row)==15 for row in h[2])
    for field,val in old[3].items():
     if field not in ['out_dir','out_name','rounds']:assert h[3][field]==val,(k,field)
    assert h[3]['ablation']=='main' and h[3]['eval_rng_neutral']==0
   w,y,r,c=h;data[d,a,m,s]=h
   assert c['dataset']==('fmnist' if d=='F' else 'cifar10') and c['rounds']==cap
   assert c['num_threads']==(4 if ((d=='F')!=(m=='oort')) else 2)
   for field,val in dict(num_clients=100,per_round=10,epochs=1,batch_size=32,lr=.05,proxy_samples=64,median_bw_mb=.65,speed_sigma=.6,bw_sigma=.8,slow_frac=.1,slow_factor=.1).items():assert c[field]==val,(k,field)
   runmap[k]=dict(source=('results/' if k==name else 'results_v03/')+name,cap=cap,end=w[-1],prefix_fields=0 if k==name else 6015)
   series[k]=[w.tolist(),y.tolist()]
   assert (str(c['alpha']),c['strategy'],c['seed'],c.get('eval_rng_neutral',0),c['per_sample_time'])==(a,m,s,int(d=='C'),.000184 if d=='F' else .0003459834)
   if m=='deadline':assert c['time_budget']==3
   if m=='deadline':fallback(k,h)
   raw[k]={'end':float(w[-1]),'step_best_micro':{t:[int(step(h,t)),int(step(h,t,True))] for t in T},'round_last_best_micro':{n:[int(y[n]),int(max(y[1:n+1]))] for n in R if n<len(y)}}
   raw[k]['checkpoints']={t:[int(j),float(w[j]),float(t-w[j]),bool(w[-1]<t)] for t in T for j in [w.searchsorted(t,'right')-1]}
   if w[-1]<=2400: coverage.append([k,w[-1],','.join(str(t) for t in T if w[-1]<t)])
  if d=='F' and m!='oort':
   for b in [False,True]:rtab.append([a,m,'best' if b else 'last']+[fmt(np.array([max(y[1:n+1]) if b else y[n] for w,y,*_ in arr(d,a,m)])/1e6) for n in R])
 for t in T:
  for m in M:
   x=endpt(d,a,m,t);b=endpt(d,a,m,t,True);nr=[w.searchsorted(t,'right')-1 for w,*_ in arr(d,a,m)];summary.append([d,a,t,m,fmt(x/1e6),fmt(b/1e6),sum(w[-1]<t for w,*_ in arr(d,a,m)),f'{np.mean(nr):.1f}'])
   if m!='deadline':pairs.append([d,a,t,m]+dif(x-endpt(d,a,'deadline',t))+dif(b-endpt(d,a,'deadline',t,True))[:2])
 for target in ([.8,.85] if d=='F' else [.25,.30]):
  hit={m:[float(w[np.flatnonzero(y>=round(target*1e6))[0]]) for w,y,*_ in arr(d,a,m)] for m in M}
  for m in M:
   for s in S:raw[key(d,a,m,s)].setdefault('first_s',{})[target]=hit[m][s]
  means={m:np.mean(v) for m,v in hit.items()};f=min((m for m in M if m!='deadline'),key=means.get);den=means['deadline'];ttt.append([d,a,target,fmt(hit['deadline'],6),f,fmt(hit[f],6),f'{means[f]/den:.4f}',f"{means['stc']/den:.4f}",f'{max(max(v) for v in hit.values()):.2f}'])
assert len(data)==120 and len(coverage)==(11 if legacy else 0)
table('A｜时间覆盖核查','目录|末时刻|未覆盖 T',coverage or [['全部 120 个，最短末时刻',min(x['end'] for x in raw.values()),'无']])
table('B｜Table 1 两个面板','α|方法|口径|'+'|'.join(map(str,R)),rtab)
# 按整数微精度求和；5 个方法的每对差号直接实现 tau-b。
u,v=np.triu_indices(5,1);perm=np.array(list(itertools.permutations(range(5))))
def tau(x,y):
 dx=np.sign(x[...,u]-x[...,v]);dy=np.sign(y[...,u]-y[...,v]);num=(dx*dy).sum(-1);den=np.sqrt((dx*dx).sum(-1)*(dy*dy).sum(-1));return np.divide(num,den,out=np.full(np.shape(num),np.nan),where=den>0)
idx=np.random.default_rng(20261227).integers(0,5,size=(10000,5));kt=[]
for a in A:
 for t in T:
  z=[]
  for m in M[:5]:z.append([[max(y[1:101]),y[100],step((w,y),t),step((w,y),t,True)] for w,y,*_ in arr('F',a,m)])
  z=np.array(z).transpose(1,0,2);ex=z.sum(0);bt=z[idx].sum(1);line=[a,t]
  for i,j in [(0,2),(1,2),(0,3),(1,3)]:
   x,y=ex[:,i],ex[:,j];r=tau(x,y);p=kendalltau(x,y);assert abs(r-p.statistic)<1e-10
   q=tau(bt[:,:,i],bt[:,:,j]);lo,hi=np.nanquantile(q,[.025,.975],method='linear');exact=np.mean(abs(tau(x,y[perm]))>=abs(r)-1e-12)
   all_bt=z[np.array(list(itertools.product(range(5),repeat=5)))].sum(1)
   full=tau(all_bt[:,:,i],all_bt[:,:,j]);assert np.isfinite(full).all()
   qfull=np.quantile(full,[.025,.975],method='inverted_cdf');ranks.append(dict(alpha=a,T=t,rule={ (0,2):'BS',(1,2):'LS',(0,3):'BB',(1,3):'LB'}[i,j],tau=float(r),lo=lo,hi=hi,valid=int(np.isfinite(q).sum()),full=qfull.tolist(),nonnegative=int((full>=0).sum()),perm=exact,auto=p.pvalue,x=x.tolist(),y=y.tolist()))
   if i==0 and j==2:
    line += [f'{r:+.4f}',f'[{lo:.4f}, {hi:.4f}]',np.isfinite(q).sum(),f'{p.pvalue:.4f}',f'{exact:.4f}']
   else:line.append(f'{r:+.4f}')
  kt.append(line)
table('C｜Fig. 2，五策略','α|T|bestR-stepT|配对 95% 百分位区间|有效次数|SciPy auto p|枚举 p|lastR-stepT|bestR-bestT|lastR-bestT',kt)
notes.append('R=100；NumPy default_rng(20261227)，一次抽 10000×5 个索引，全方法、两轴、各格共用；线性分位数。枚举固定第一向量，对第二向量穷举 120 个标号排列，双尾按绝对值 ≥ 观测。仅作排序参考。')
table('D｜Table 4，原日志所有方法每格五种子均首达','数据|α|目标|D 秒|最快基线|基线秒|最快/D|STC/D|六法最迟首达秒',ttt)
table('E｜Table 2 / Table S1','数据|α|T|方法|step|best|提前结束数|平均完成轮数',summary)
table('F｜Table 3，比较方 − D','数据|α|T|比较方|step 差|胜/平/负|符号 p|best 差|胜/平/负',pairs)
a4=[]
for mode in ['bw0','default','bw15','slow0','slow20','tau1.5','tau2','tau3','tau4','tau5']:
 sweep=mode.startswith('tau');cap=400 if sweep else 200
 for m in (['deadline'] if sweep else M[:5]):
  vals=[]
  for s in range(3):
   k=key('F','0.1',m,s) if mode in ['default','tau3'] else (f'a4_fmnist_sweep_{mode}_a0.1_s{s}' if sweep else f'a4_{mode}_fmnist_{m}_a0.1_s{s}')
   h=hist(k);w,y=h[:2];w=w[:cap+1];y=y[:cap+1];assert len(y)==cap+1
   if m=='deadline' and not mode in ['default','tau3']:fallback(k,h)
   assert w[-1]>=300
   a4raw.append([mode,m,s,float(w[-1]),float(y[-1]/1e6),float(step((w,y),300)/1e6),float(step((w,y),600)/1e6)])
   vals.append([w[-1],y[-1]/1e6]+[step((w,y),t)/1e6 for t in [300,600]])
  w,y,h3,h6=np.array(vals).T;a4.append([mode,m,fmt(w,6),fmt(y),fmt(h3),sum(w<300),fmt(h6),sum(w<600)])
assert not list((root/'results').glob('a4_*oort*'))
table('G｜Table 5：环境统一截 200 轮，扫描截 400 轮','组别|方法|末时刻|末精度|step300|提前数|step600|提前数',a4)
checks=[]
for m in ['fedavg','stc','deadline']:
 tmp=[]
 for s in range(3):
  k=f'sanity_fmnist_{m}_a0.1_s{s}';r=read(k,'results_sanity','timing.csv');c=json.loads(fetch(f'results_sanity/{k}/config.json'));assert len(r)==100 and c['speed_sigma']==c['slow_frac']==0
  ref=read(k,'results_sanity');assert len(ref)==len(r) and all(x['round']==z['round'] and abs(float(x['pred_round_s'])-float(z['round_time_s']))<.000056 for x,z in zip(r,ref))
  if m=='deadline':assert all(int(x['fallback'])==0 for x in ref)
  tmp.extend([[float(x['real_round_s']),float(x['pred_round_s'])] for x in r])
 x,y=np.array(tmp).T;err=x-y;checks.append([m,len(x),max(y),max(x),sum(x>3),f'{np.mean(abs(err)/y)*100:.4f}%',f'{np.mean(err/y)*100:+.4f}%',fmt(err,6),f'{np.median(err):.6f}'])
table('H｜计时核查，超过 3 秒只对 DeadlineFed 有约束含义','方法|轮|预测最大|实测最大|超过 3 s|绝对相对误差均值|有符号均值|残差秒|中位秒',checks)
notes.append(f'模拟去重后 {len(fb)} 个 DeadlineFed 运行，{sum(n for n,_ in fb.values())} 轮，fallback 和日志越界均为 0；并发检查另计 300 个 DeadlineFed 轮。')
# 校验实际标签数，再独立按 data.py 的逐类划分与 systems.py 的 profile 规则复算；只解析本地标签操作码。
labels={'F':np.frombuffer(fetch('data/FashionMNIST/raw/train-labels-idx1-ubyte'),dtype=np.uint8,offset=8)};cl=[]
for b in range(1,6):
 got=[];on=False
 for op,arg,pos in pickletools.genops(fetch('data/cifar-10-batches-py/data_batch_'+str(b))):
  if op.name=='SHORT_BINUNICODE' and arg=='labels':on=True
  if on and op.name=='BININT1':got.append(arg)
  if len(got)==10000:break
 assert len(got)==10000;cl.extend(got)
labels['C']=np.array(cl);prof=[];keep=[]
for d,a,s in itertools.product('FC',A,S):
 n=np.zeros(100,dtype=int);rng=np.random.default_rng(s);assert np.all(np.bincount(labels[d])==(6000 if d=='F' else 5000))
 for cls in range(10):
  ids=np.flatnonzero(labels[d]==cls);rng.shuffle(ids);v=rng.dirichlet(np.full(100,float(a)))*len(ids);b=np.floor(v).astype(int);b[np.argsort(-(v-b))[:len(ids)-b.sum()]]+=1;n+=b
 w,y,r,c=data[d,a,'deadline',s];P=int(r[1]['bytes_down'])//(4*int(r[1]['n_selected']));rng=np.random.default_rng(s+777);speed=rng.lognormal(0,.6,100);speed[:10]*=.1;bw=rng.lognormal(np.log(.65),.8,100)*1e6
 tc=n*c['per_sample_time']/speed+4*P/bw;grid=[1,.5,.25,.1,.05,.02,.01,.001];q=np.array([next((g for g in grid if (4*P if g==1 else 8*round(g*P))/bw[i]<=3-tc[i]+1e-9),0) if n[i] else 0 for i in range(100)]);f=q>0
 assert all(int(x['feasible_n'])==sum(f) for x in r[1:]);prof.append([d,a,s,sum(n>0),n[n>0].min(),n.max(),math.ceil(n.max()/32),sum(f),f'{100*n[f].sum()/n.sum():.3f}%',min(q[f]),sum(q==1),math.ceil(n[f].max()/32)])
 if d=='F' and a=='0.1' and s<3:
  r=r[:401];count=sum(int(x['n_selected']) for x in r[1:]);keep.append([s,count,sum(float(x['avg_keep'])*int(x['n_selected']) for x in r[1:])/count,sum(int(x['bytes_up']) for x in r[1:])/(4*P*count)])
table('I｜静态划分重建；可行数已逐轮对日志，样本份额是可接触上界','数据|α|种子|活跃|最少正样本|最多样本|全活跃最大步|可行|可行样本占比|最小 qmax|可稠密|可行最大步',prof)
table('J｜机制对照依据，原 A3，轮 1–400','种子|参与次数|按参与加权保留比|上传/全稠密',[[s,n,f'{q:.8f}',f'{u:.8f}'] for s,n,q,u in keep]);notes.append('三种子等权均值：保留比 %.8f，上传/全稠密 %.8f。'%tuple(np.mean(keep,axis=0)[2:]))
pilot=hist('e3_pilot_oort_cifar_a0.1_s0')[0];assert math.ceil(2400*1.3/(pilot[-1]/20))+10==109
for name in ['calibration_summary','cifar_timing_a0.1_s0','cifar_timing_a0.5_s0']:fetch('calibration/'+name+'.json')
for name in ['fedsim/data.py','fedsim/simulator.py','fedsim/strategies.py','fedsim/systems.py','tools/real_clock_sanity.py','run_e3_oort_cifar.ps1']:fetch(name)
assert len(fb)==44 and sum(n for n,_ in fb.values())==(20200 if legacy else 25200)
np.save(out/'indices.npy',idx)
for name,obj in [('rank_audit',ranks),('run_map',runmap),('a4',a4raw),('series',series),('sources',manifest),('by_seed',raw),('fallback',fb)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=1,ensure_ascii=False),encoding='utf8')
(out/'evidence.md').write_text('\n\n'.join(notes)+'\n',encoding='utf8');print(len(data),len(fb),len(manifest));print(*kt,*ttt,*prof,*keep,sep='\n')
