# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys,os,psutil,hashlib,collections,json,time
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parents[1]
lab=root.parent
prior=lab/'dimension_38'; old=lab/'meta_flip_37'
src=lab/'source76'; res=root/'results'; tmp=root/'tmp'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def save(p,doc):
    p.write_text(json.dumps(doc,ensure_ascii=False,indent=2,default=lambda v:v.item())+'\n',encoding='utf-8',newline='\n')
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert len(psutil.Process().cpu_affinity())==1
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
assert sha(prior/'results/open18.jsonl')=='d7618373af4a8790c3d2cc278523f9fa4d7c56627f95a8c6ae9735b63920034f'
cases=[json.loads(l)for l in (prior/'results/open18.jsonl').read_text().splitlines()]
sys.path.insert(0,str(prior/'chair'))
from unknowns import el,row,span,peel
from frontier import ranks,W
def candidates(rank,k):
    n=len(rank);H=n//2
    wh=np.array(W(list(map(int,rank))),np.int64)
    par=np.array(W([1-2*(int(v)&1)for v in rank]),np.int64)
    idx=np.arange(n)
    ss=k*H-wh[0]-H+par//2
    for p in np.nonzero(ss>=0)[0]:
        s=ss[p]
        if s%2:continue
        L=wh-par[idx^p]//2;L[0]+=H
        hi=(s-L)//H;lo=np.maximum(0,(H-1-s-L)//H)
        hi[0]=lo[0]=0
        if np.any(hi<lo)or hi.sum()<k or lo.sum()>k:continue
        yield int(p),int(s),L,lo,hi
def summary(r,k):
    n=len(r);H=n//2
    hs=Counter();ps=Counter();sl=Counter()
    for p,s,L,lo,hi in candidates(r,k):
        hs[(int(lo.sum()),int(hi.sum()))]+=1;sl[s]+=1
        vs=np.nonzero(hi)[0]
        if len(vs)>400:ps[-1]+=1;continue
        while len(vs):
            a=L[vs]
            ok=a[:,None]+a[None,:]+L[vs[:,None]^vs[None,:]]<=s-2*H
            np.fill_diagonal(ok,True)
            keep=ok@hi[vs]>=k
            if np.all(keep):break
            if np.any(lo[vs[~keep]]):vs=[];break
            vs=vs[keep]
        if len(vs):ps[len(vs)]+=1
    return dict(possible=hs.total(),modes=hs.most_common(3),sl=sl.most_common(3),after=ps.total(),allowed=ps.most_common(3))
if __name__=='__main__':
    out={}
    for i,c in enumerate(cases):
        p=peel(c['terms'])
        print(i,c['parent'],len(p),c['factor_dims'], 'symmetric',all(a==b for a,b,w in p),flush=True)
        for z in range(3):
            r=ranks(p,z);assert sum(r)==next(a[2] for a in c['tests']if a[0]==z)
            f=summary(r,len(p)-1)
            out[f'{i}_{z}']=f
            if z!=1:print(z,Counter(r),f,flush=True)
    save(res/'profiles.json',out)
