"""送审诊断。用法：python diagnostics.py <实验根> <全新输出目录> [check.py 的复算目录]。"""
from pathlib import Path
from decimal import Decimal as D
from itertools import combinations, permutations, product
from math import sqrt
import sys, csv, json, hashlib
import numpy as np
from scipy.stats import kendalltau
from timing_table import timing

root,out=map(Path,sys.argv[1:3]);src=Path(sys.argv[3]) if len(sys.argv)>3 else Path(__file__).parent/'rebuilt'
assert __debug__ and not out.exists()
out.mkdir(parents=True);timing(root,out)
def load(key):return json.loads((src/(key+'.json')).read_bytes())
def save(key,cols,data):
    with (out/(key+'.csv')).open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp); w.writerow(cols.split());w.writerows(data)
    print(key,len(data))
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
methods=['fedavg','fedprox','stc','poc','deadline','oort'];sets=['FashionMNIST','CIFAR-10'];alpha=['0.1','0.5'];seeds=range(5)
fields='round wall_time_s round_time_s bytes_up bytes_down n_selected avg_keep test_loss test_acc feasible_n fallback over_budget_s sel_slow_frac sel_mean_samples sel_mean_bw'.split()
runs=load('run_map');series=load('series');logs={};prefix=[];sources={}
for old,r in runs.items():
    key=r['source'];path=root/key;cfg=json.loads((path/'config.json').read_bytes());h=read(path/'history.csv');d=sets[int(cfg['dataset']=='cifar10')];m=cfg['strategy'];a=str(cfg['alpha']);s=cfg['seed']
    assert len(h)==r['cap']+1 and float(h[-1]['wall_time_s'])>2400
    w=np.array([int(D(v['wall_time_s'])*10000) for v in h]);y=np.array([int(D(v['test_acc'])*10**6) for v in h]);assert np.array_equal(w/10000,series[old][0]) and y.tolist()==series[old][1]
    logs[d,a,m,s]=(w,y)
    if r['prefix_fields']:
        ref=read(root/'results'/old/'history.csv'); assert len(ref)==401 and list(ref[0])==list(h[0])==fields
        bad=sum(u[k]!=v[k] for u,v in zip(ref,h) for k in fields);assert not bad
        prefix.append([d,m,a,s,'results/'+old,key,len(fields),len(ref),400,bad])
assert len(logs)==120 and len(prefix)==11
print('rounds',sum(len(y)-1 for w,y in logs.values()))
save('replay_prefix_check','dataset method alpha seed original_dir replayed_dir fields_compared rows_compared prefix_end_round mismatches',prefix)
# 以 check.py 对实际训练标签和各轮 feasible_n 的重建为准。
txt=(src/'evidence.md').read_text(encoding='utf8').split('## I｜')[1].split('## J｜')[0]
coverage=[]
for line in txt.splitlines():
    if not line.startswith(('|F|','|C|')):continue
    row=line.strip('|').split('|');row[0]=sets[int(row[0]=='C')];row[8]=row[8].rstrip('%');coverage.append(row)
assert len(coverage)==20
save('coverage','dataset alpha seed active_clients min_positive_examples max_examples max_steps_active feasible_clients feasible_example_pct min_qmax dense_feasible max_steps_feasible',coverage)
def scores(d,a,t,rule='step',delay=0):
    values=[];indices=[]
    for m in methods:
        v=[];ids=[]
        for s in seeds:
            w,y=logs[d,a,m,s];clock=w+np.arange(len(w))*(delay if m=='deadline' else 0)
            j=int(clock.searchsorted(t*10000,'right'))-1;assert 0<=j<len(w)-1
            v.append(int(y[j] if rule=='step' else max(y[:j+1])));ids.append(j)
        values.append(v);indices.append(ids)
    return np.array(values),indices

def tau(x,y):
    pairs=[]
    for i,j in combinations(range(len(x)),2):
        pairs.append(int(np.sign(x[i]-x[j])*np.sign(y[i]-y[j])))
    c=pairs.count(1);dis=pairs.count(-1);nx,ny=[sum(v[i]!=v[j] for i,j in combinations(range(len(v)),2)) for v in [x,y]]
    b=(c-dis)/sqrt(nx*ny);assert abs(kendalltau(x,y,variant='b').statistic-b)<1e-12
    return b,c,dis,pairs
loo=[];near=[];six=[];sens=[];short=[]
for d,a in product(sets,alpha):
    X=np.array([[logs[d,a,m,s][1][100] for s in seeds] for m in methods]);Y=scores(d,a,1200)[0]
    b,c,e,_=tau(X.sum(1),Y.sum(1));print('six LS',d,a,b);six.append([d,a,100,1200,c,e,b,*X.mean(1)/1e6,*Y.mean(1)/1e6])
    for t in [590,600,610]:
        v=scores(d,a,t)[0].mean(1)/1e6;gap=v[5]-v[4];near.append([d,a,t,*v,round(gap,8),methods[np.argmax(v)]]);print('near',d,a,t,round(gap,8),methods[np.argmax(v)])
    for t,rule in product([300,600,1200,1800,2400],['step','best']):
        v=scores(d,a,t,rule)[0]
        for omitted in seeds:
            z=np.delete(v,omitted,axis=1).sum(1);top='|'.join(m for m,u in zip(methods,z) if u==max(z));gap=(z[5]-z[4])/4e6
            loo.append([d,a,t,rule,omitted,*z/4e6,gap,top])
            if rule=='step' and t<=600:short.append(top=='deadline')
            if (d[0],a,t,rule,omitted) in [('F','0.1',2400,'step',3),('C','0.1',1200,'step',1),('C','0.1',1200,'best',4),('F','0.5',1200,'best',3)]:print('influence',d,a,t,rule,omitted,gap)
print('short LOO',sum(short),len(short))
save('six_method_kendall','dataset alpha R T concordant discordant tau_b '+' '.join(k+'_'+m for k in ['last','step'] for m in methods),six)
save('nearby_budgets','dataset alpha T '+' '.join(methods)+' O_minus_D highest_step',near)
save('leave_one_out','dataset alpha T rule omitted_seed '+' '.join(methods)+' O_minus_D highest',loo)
for delay in [0,500,1000,1500,2000]:
    v,j=scores(sets[0],'0.5',600,delay=delay);u=v.sum(1);sens.append([sets[0],0.5,600,delay/1e4,u[4]/5e6,u[5]/5e6,(u[5]-u[4])/5e6,*j[4],*v[4]/1e6])
print('delta',sens);save('delta_stress','dataset alpha T delta_s deadline oort O_minus_D r0 r1 r2 r3 r4 acc0 acc1 acc2 acc3 acc4',sens)
d,a=sets[0],'0.5';x=np.array([sum(max(logs[d,a,m,s][1][1:101]) for s in seeds) for m in methods[:5]])
y=scores(d,a,2400)[0][:5].sum(1);b,c,e,pairs=tau(x,y);num=sum(abs(tau(x,np.array(v))[0])>=abs(b)-1e-12 for v in permutations(y));print('tie',x,y,b,c,e,num)
save('kendall_tie_pairs','method1 method2 best100_1 best100_2 step2400_1 step2400_2 sign_product',[[methods[i],methods[j],x[i]/5e6,x[j]/5e6,y[i]/5e6,y[j]/5e6,k] for (i,j),k in zip(combinations(range(5),2),pairs)])
