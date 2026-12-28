"""Audit helper | 仅读取原图、标签和首行选人记录，独立核查初始排名，不训练。"""
from pathlib import Path
import sys,json,numpy as np,torch
from torch import nn
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
data=root/'data/FashionMNIST/raw';torch.set_num_threads(4)
x=np.frombuffer((data/'train-images-idx3-ubyte').read_bytes(),np.uint8,offset=16).reshape(60000,784)
y=np.frombuffer((data/'train-labels-idx1-ubyte').read_bytes(),np.uint8,offset=8)
for seed in range(3):
 rng=np.random.default_rng(seed);indices=[[] for _ in range(100)]
 for cls in range(10):
  ids=np.flatnonzero(y==cls);rng.shuffle(ids);v=rng.dirichlet(np.full(100,.1))*len(ids);n=np.floor(v).astype(int);n[np.argsort(n-v)[:len(ids)-sum(n)]]+=1
  for i,chunk in enumerate(np.split(ids,np.cumsum(n)[:-1])):indices[i].extend(chunk)
 torch.manual_seed(seed);net=nn.Sequential(nn.Linear(784,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10)).eval()
 with (root/f'results_v03/v03_mech_deadline_fixed001_fmnist_a0.1_s{seed}_r400/selection.jsonl').open() as fp:z=json.loads(fp.readline())
 scores={}
 with torch.no_grad():
  for i in z['feasible_ids']:
   idx=sorted(indices[i])[:64];inputs=(torch.tensor(x[idx],dtype=torch.float32)/255-.2860)/.3530;loss=nn.functional.cross_entropy(net(inputs),torch.tensor(y[idx],dtype=torch.long)).item();scores[i]=(loss+1e-6)*len(indices[i])/z['denominator_s'][str(i)]
 ids=sorted(scores,key=scores.get,reverse=True)[:10];assert ids==z['train_order'],(seed,ids,z['train_order']);print(seed,ids)
