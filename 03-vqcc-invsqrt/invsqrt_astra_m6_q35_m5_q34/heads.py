# SPDX-License-Identifier: Apache-2.0
"""Fold the first five rows on 24 bits. Synthesize sign differences over exact care sets."""
import numpy as np
from pathlib import Path
from itertools import combinations
import json,sys
from vendor import invsqrt_fk_minand_sb as SAT
from pysat.solvers import Solver
from prefix import anf
from core import ROOT

def fit(ins,tgt,limit=4):
    # Find a small XOR/AND DAG over all specified input combinations.
    n=len(ins)
    key=sum(w<<i for i,w in enumerate(ins))
    ids,ix,inv=np.unique(key,return_index=True,return_inverse=True)
    if not np.all(tgt[ix][inv]==tgt):return
    pats={tuple(int(k>>i&1) for i in range(n)):(int(v),) for k,v in zip(ids,tgt[ix])}
    for size in range(limit+1):
        cs,coef=SAT.encode(pats,n,1,size)
        with Solver(name='cadical195',bootstrap_with=cs) as s:
            s.conf_budget(18000)
            ok=s.solve_limited()
            if ok:
                form=SAT.extract(set(x for x in s.get_model() if x>0),coef,n,1,size)
                assert all(SAT.evaluate(form,n,p)==y for p,y in pats.items())
                return form

def formulas(m):
    # Conservative interval grid. All results checked on every true input.
    v=np.arange(1<<m)
    d=(2<<m)+2*v+1
    bound=1<<(26-m)
    u=np.linspace(np.maximum(-bound,-(1<<27)//(d+1)-10),np.minimum(bound-1,(1<<27)//(d-1)+10),2049,dtype=np.int64).T.ravel()
    v=np.repeat(v,2049)
    d=(2<<m)+2*v+1
    V=(1<<27)+u
    sig={};words={}
    for t in range(25-m,12-m,-1):
        sig[t]=(V<0).astype(np.int64)
        words[t]=V
        V=V-(1-2*sig[t])*(d<<t)
    data={f'v{j}':v>>j&1 for j in range(m)}
    for j in range(14,26):data[f'w{j}']=1-sig[j-m-1]
    result={}
    def one(name,choices,target,limit=4):
        for inputs in choices:
            xx=[data[z] for z in inputs]
            a=anf(xx,target,len(xx))
            if a is None:continue
            rec={'inputs':inputs,'anf':a}
            print(name,inputs,'polynomial',len(a),flush=True)
            result[name]=rec
            if len(inputs)<=7:
                r=fit(xx,target,limit)
                if r:
                    print('gates',len(r['gates']),flush=True)
                    rec.update(r)
            return
        raise ValueError(name)
    M=[f'v{j}' for j in range(m-1,-1,-1)]
    for i in (23,22,21):
        t=i-m
        data['r']=words[t]>>23&1
        z=sig[t+1]^sig[t]
        one('f'+str(i),[M[:h]+['r'] for h in range(2,m+1)],z,4)
    for j in ([22,23,24,21] if m==6 else [22,23,24]):
        one('w'+str(j),[M[:h]+['w'+str(j-1)] for h in range(1,m+1)],data['w'+str(j)],4)
    for j in [m-2,m-3,m-4]:
        # A leading divisor digit is determined by the high reciprocal
        # and a few of the retained lower divisor digits.
        options=[]
        for h in range(3,10):
            for r in range(0,j+1):
                options.append([f'v{t}' for t in range(j-1,j-r-1,-1)]+[f'w{w}' for w in range(25-h,25)])
        one('ret'+str(j),sorted(options,key=len),data['v'+str(j)],4)
    (ROOT/f'analysis/head{m}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for m in (6,5):
        try:formulas(m)
        except Exception:
            import traceback;traceback.print_exc()
