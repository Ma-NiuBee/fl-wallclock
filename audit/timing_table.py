"""从已记录的两个时长重算误差；不使用已舍入的 rel_err。"""
from pathlib import Path
from decimal import Decimal as D
import csv, sys, json, statistics as st, hashlib

def timing(root, out):
    pairs=[]; misses=[]; sources={}
    for seed in range(3):
        run=root/'results_sanity'/f'sanity_fmnist_deadline_a0.1_s{seed}'
        cfg=json.loads((run/'config.json').read_bytes()); assert cfg['seed']==seed and cfg['num_threads']==1 and cfg['strategy']=='deadline'
        assert cfg['per_sample_time']==0.00011251088699436694 and cfg['slow_frac']==cfg['speed_sigma']==0
        data=run/'timing.csv'; sources[data.relative_to(root).as_posix()]=hashlib.sha256(data.read_bytes()).hexdigest()
        with data.open(encoding='utf-8-sig') as fp: rows=list(csv.DictReader(fp))
        assert [int(v['round']) for v in rows]==list(range(1,101))
        misses.append(sum(D(v['real_round_s'])>3 for v in rows))
        for v in rows:
            p,m=D(v['pred_round_s']),D(v['real_round_s']); assert min(p,m)>0
            pairs.append((seed,int(v['round']),'deadline',p,m,m-p,(m-p)/p))
    p,m,e,a=list(zip(*pairs))[3:];avg=st.mean
    summary=dict(n=len(p),misses=sum(misses),misses_by_seed=misses,miss_pct=100*sum(misses)/len(p),
        max_predicted_s=max(p),max_measured_s=max(m),mean_absolute_relative_pct=100*avg(map(abs,a)),
        signed_relative_pct=100*avg(a),residual_mean_s=avg(e),residual_sd_s=st.stdev(e),
        residual_median_s=st.median(e),residual_min_s=min(e),residual_max_s=max(e),sources=sources)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'timing_300.csv').open('x',encoding='utf8',newline='') as fp:
        w=csv.writer(fp);w.writerow('seed round method predicted_s measured_s residual_s rel_err_full'.split());w.writerows(pairs)
    with (out/'timing_300_summary.json').open('x',encoding='utf8') as fp:json.dump(summary,fp,indent=2,default=float)
    print(summary)
if __name__=='__main__':timing(Path(sys.argv[1]),Path(sys.argv[2]))
