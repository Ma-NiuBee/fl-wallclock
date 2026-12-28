"""只读校验：python audit/consistency_check.py [B2 底本目录]。无需训练工程。"""
from pathlib import Path
from itertools import permutations, combinations
from statistics import mean, stdev, median
from bisect import bisect_right
from math import sqrt
from decimal import Decimal as D
import csv, json, re, sys
if not __debug__: raise RuntimeError('请勿使用 -O')
p=Path(__file__).resolve().parent.parent
a=p/'audit/rebuilt';tex=p/'tex';fig=p/'plots/fig2'
def load(n):return json.loads((a/(n+'.json')).read_bytes())
def rows(n):
    with (a/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(x,y):assert abs(float(x)-float(y))<1e-10,(x,y)
R=load('run_map');S=load('series');raw=load('by_seed')
assert len(S)==120 and set(S)==set(R)==set(raw) and sum(len(y)-1 for w,y in S.values())==47170
assert min(w[-1] for w,y in S.values())==2406.5877
pref=rows('replay_prefix_check');assert len(pref)==11 and sum(r['method']=='deadline' for r in pref)==10
assert {r['replayed_dir'] for r in pref}=={r['source'] for r in R.values() if r['prefix_fields']==6015}
assert all([r[k] for k in ['fields_compared','rows_compared','prefix_end_round','mismatches']]==['15','401','400','0'] for r in pref)
M='fedavg fedprox stc poc deadline oort'.split();F,C='FashionMNIST','CIFAR-10';settings=[(d,b) for d in (F,C) for b in ('0.1','0.5')]
K={}
for key in S:
    d=F if 'fmnist' in key else C;m,=[m for m in M if m in key];K[d,key[-6:-3],m,int(key[-1])]=key
assert len(K)==120

def values(d,b,m,t,rule='step',delta=0):
    out=[]
    for i in range(5):
        w,y=S[K[d,b,m,i]]
        if rule in ('last','roundbest'):out.append(y[100] if rule=='last' else max(y[1:101]));continue
        j=bisect_right([round(x*10000)+r*round(delta*10000) for r,x in enumerate(w)],t*10000)-1
        out.append(y[j] if rule=='step' else max(y[:j+1]))
    return out

def gap(d,b,t,rule='step',m='oort'):
    return (sum(values(d,b,m,t,rule))-sum(values(d,b,'deadline',t,rule)))/5e6
ratios=[]
for j,(d,b) in enumerate(settings):
    for t,expected in zip([600,1200,1800,2400],[[-.01242,-.01524,.00588,-.01702],[-.00776,.00830,-.00028,.00320],[-.09422,-.00558,.01368,.02828],[-.08982,.01452,.03528,.05620]][j]):eq(gap(d,b,t),expected)
    eq(gap(d,b,1200,'best'),[-.00522,-.00084,.00388,.00768][j]);eq(gap(d,b,2400,m='stc'),[-.01610,.00284,.00612,.03792][j])
    for target in ([.8,.85] if d==F else [.25,.3]):
        means={}
        for m in M:
            hits=[]
            for i in range(5):
                k=K[d,b,m,i];w,y=S[k];hit=next(x for x,v in zip(w,y) if v>=target*1e6);eq(hit,raw[k]['first_s'][str(target)]);hits.append(hit)
            means[m]=mean(hits)
        ratios.append(round(min(means[m] for m in M if m!='deadline')/means['deadline'],4))
assert ratios==[2.0267,1.2371,3.1281,1.7129,4.7936,3.1797,5.9583,8.8842]
assert sum(x>2400 for r in raw.values() for x in r['first_s'].values())==7

def tau(x,y):
    pairs=list(combinations(range(len(x)),2));sign=lambda z:(z>0)-(z<0)
    u,v=([sign(z[i]-z[j]) for i,j in pairs] for z in (x,y))
    return sum(i*j for i,j in zip(u,v))/sqrt(sum(map(abs,u))*sum(map(abs,v)))
six=rows('six_method_kendall');assert len(six)==4
for row,setting,t in zip(six,settings,[-.6,-11/15,-.2,-.2]):
    assert (row['dataset'],row['alpha'])==setting
    x,y=([sum(values(*setting,m,1200,r)) for m in M] for r in ('last','step'))
    eq(tau(x,y),t);eq(row['tau_b'],t)
x,y=([sum(values(F,'0.5',m,2400,r)) for m in M[:5]] for r in ('roundbest','step'))
assert sum(abs(tau(x,z))>=abs(tau(x,y))-1e-12 for z in permutations(y))==76
pairs=rows('kendall_tie_pairs');assert len(pairs)==10 and [sum(int(r['sign_product'])==k for r in pairs) for k in (1,-1,0)]==[3,6,1]
for row,(i,j) in zip(pairs,combinations(range(5),2)):
    assert [row['method1'],row['method2']]==[M[i],M[j]]
    for l,n in enumerate((i,j),1):eq(row[f'best100_{l}'],x[n]/5e6);eq(row[f'step2400_{l}'],y[n]/5e6)
ranks=load('rank_audit');assert ranks==json.loads((fig/'data.json').read_bytes())
r,=[r for r in ranks if (r['rule'],r['T'],r['alpha'])==('BS',2400,'0.5')];eq(tau(x,y),-3/sqrt(90));eq(r['tau'],tau(x,y));eq(r['perm'],76/120);assert [r['lo'],r['hi']]==[-.8,.4] and r['x']==x and r['y']==y
with (fig/'values.csv').open(encoding='utf-8-sig') as f:
    z,=[v for v in csv.DictReader(f) if (v['alpha'],v['T'],v['rule'])==('0.5','2400','BS')];eq(z['old'],-r['tau']);eq(z['tau'],r['tau'])
coverage=rows('coverage');assert len(coverage)==20
for j,(d,b) in enumerate(settings):
    data=[z for z in coverage if (z['dataset'],z['alpha'])==(d,b)];assert len(data)==5
    span=lambda key:[op(float(row[key]) for row in data) for op in (min,max)]
    assert span('feasible_example_pct')==[[67.82,79.623],[69.74,78.872],[6.29,9.17],[7.478,13.76]][j]
    assert span('feasible_clients')==[[75,79],[74,81],[8,15],[8,15]][j] and span('max_steps_feasible')[1]==[92,45,47,34][j]
near=rows('nearby_budgets');loo=rows('leave_one_out');assert len(near)==12 and len(loo)==200
short=0;influence={}
for z in near+loo:
    d,b,t=z['dataset'],z['alpha'],int(z['T']);rule=z.get('rule','step');omit=int(z.get('omitted_seed','-1'));scores={}
    for m in M:
        v=values(d,b,m,t,rule);scores[m]=mean(x for i,x in enumerate(v) if i!=omit)/1e6;eq(z[m],scores[m])
    eq(z['O_minus_D'],scores['oort']-scores['deadline']);best='|'.join(k for k in M if scores[k]==max(scores.values()));assert best==z.get('highest',z.get('highest_step'))
    if omit>=0:
        if rule=='step' and t<=600:assert best=='deadline';short+=1
        influence[d,b,t,rule,omit]=float(z['O_minus_D'])
assert short==40 and [influence[k] for k in [(F,'0.1',2400,'step',3),(C,'0.1',1200,'step',1),(C,'0.1',1200,'best',4),(F,'0.5',1200,'best',3)]]==[.0022,.00235,-.0002,.000425]
stress=rows('delta_stress');assert len(stress)==5
for j,z in enumerate(stress):
    eq(z['delta_s'],j/20);v=values(F,'0.5','deadline',600,delta=j/20);eq(z['deadline'],mean(v)/1e6);eq(z['deadline'],[.85248,.85230,.84688,.84072,.84526][j]);eq(z['oort'],.84472);eq(z['O_minus_D'],.84472-mean(v)/1e6)
T=rows('timing_300');stats=load('timing_300_summary');assert len(T)==stats['n']==300
assert {(int(z['seed']),int(z['round'])) for z in T}=={(i,j) for i in range(3) for j in range(1,101)}
res=[];rel=[];miss=[0,0,0]
for z in T:
    h,k=D(z['predicted_s']),D(z['measured_s']);res.append(k-h);rel.append((k-h)/h);miss[int(z['seed'])]+=k>3
    assert z['method']=='deadline' and D(z['residual_s'])==res[-1] and D(z['rel_err_full'])==rel[-1]
assert miss==stats['misses_by_seed']==[24,1,9] and stats['misses']==34
for key,n in dict(mean_absolute_relative_pct=100*mean(map(abs,rel)),signed_relative_pct=100*mean(rel),residual_mean_s=mean(res),residual_sd_s=stdev(res),residual_median_s=median(res),residual_min_s=min(res),residual_max_s=max(res),max_predicted_s=max(D(z['predicted_s']) for z in T),max_measured_s=max(D(z['measured_s']) for z in T)).items():eq(stats[key],n)
eq(stats['mean_absolute_relative_pct'],2.0308125879369343);eq(stats['residual_mean_s'],.05485753333333);eq(stats['max_measured_s'],3.08751);eq(stats['max_predicted_s'],2.99526)
body=lambda k:(tex/k).read_text(encoding='utf8')
for f,terms in {'abstract.tex':['120','2400','three-second','300','600','1200','2.03','34','3.0875'],'01-opening.tex':['2.03','34','0.00776'],'05-results.tex':['76/120=0.6333','-0.3162','-0.7333','-0.2000','0.000425','+0.00220','-0.00020','+0.00235','0.00492','0.00454','34 of 300','3.0875','0.0549','1.24 to 8.88','0.0562','0.0379','0.00388','0.00084'],'06-08-close.tex':['0.85248','0.85230','0.84688','0.84072','0.84526','0.84472','The theory does not explain the empirical ordering.'],'tables/ranks.tex':['-0.3162','0.6333','0.4000']}.items():
    for term in terms:assert term in body(f),(f,term)
assert not any(re.search(r'Permutation \$p\$|significantly superior|\+0\.3162',f.read_text(encoding='utf8')) for f in tex.rglob('*.tex'))
assert len(list((p/'audit/legacy_silicon').glob('*.csv')))==7 and not (p/'audit/silicon').exists()
if len(sys.argv)>1:
    base=Path(sys.argv[1]);assert len(list((base/'tex/tables').glob('*.tex')))==8
    for q in (base/'tex/tables').glob('*.tex'):
        data=lambda path:[line for line in path.read_bytes().splitlines() if b'&' in line and b'midrule' not in line]
        assert data(q)==data(tex/'tables'/q.name),q.name
    for folder in ['plots','tex/figures','audit/rebuilt','audit/b2','audit/legacy','audit/silicon']:
        for q in (base/folder).rglob('*'):
            if q.is_file():assert q.read_bytes()==(p/folder.replace('audit/silicon','audit/legacy_silicon')/q.relative_to(base/folder)).read_bytes(),q
    print('B2：八张表数据行、图表资产、历史输入与原审计底稿一致。')
print('通过：120 条轨迹，47170 轮，11 条回放记录，240 个首达值，六法与五法排名，20 项覆盖，12 项相邻预算，200 项留一，5 项附加时间，300 对计时。')
