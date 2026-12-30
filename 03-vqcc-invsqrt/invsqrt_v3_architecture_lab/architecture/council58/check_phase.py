# SPDX-License-Identifier: Apache-2.0
"""Independent integer checker. No LP, no numeric caches, no external solvers.
The only model dependency is the original arithmetic for the 425 inputs.
"""
from pathlib import Path
import os,json,sys,math,hashlib
for e in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[e]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from numeric import main

def features(y,k):
    # Reconstruct the streamed rotation controls independently of router.py.
    word=y<<k
    for j in range(k):
        a=(j//4)*4+((j-k)%4)
        word|=((y>>a)&1)<<j
    if k==9:
        for i in [4,8]:
            word=(word&~(1<<i))|(((y>>3)&1)<<i)
        word^=((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&1)<<11
    word=(word&~1)|((y^min(k,7)^(min(k,7)>>1))&1)
    return word&((1<<33)-1)
def distance(x,m):return min(x%m,(-x)%m)

def run():
    data=json.loads((HERE/'phase_certificate.json').read_text())
    rows=data['cases']+[data['ceiling']]
    assert sorted(d['drop']for d in data['cases'])==list(range(33)) and rows[-1]['drop'] is None
    ids=sorted({x for d in rows for x in d['x']})
    assert ids[0]>=1 and ids[-1]<=3133452 and len(ids)==data['distinct_inputs']
    k,q,p,_,_=adjust_pre_div2(np.asarray(ids,dtype=np.int64))
    u=(2*p+correction()[(p>>7)+2048])&~1
    ys=[main(q,u|b)[0]for b in (0,1)]
    truth={}
    for i,x in enumerate(ids):
        a=math.isqrt((1<<130)//x)
        truth[x]=((a+1)//2,a>>25,[features(int(y[i]),int(k[i]))for y in ys])
    for d in rows:
        bit=d['drop'];mask=(1<<33)-1
        if bit is not None:mask^=1<<bit
        budget=target=0
        assert len(d['signed_weights'])==len(d['x'])
        assert sum(d['signed_weights'])==0 and sum(map(abs,d['signed_weights']))==d['denominator']>0
        sums=[0]*33
        for x,m in zip(d['x'],d['signed_weights']):
            ref,tol,ab=truth[x]
            assert ((ab[0]^ab[1])&mask)==0
            target+=ref*m;budget+=tol*abs(m)
            for k0 in range(33):sums[k0]+=m*((ab[0]&mask)>>k0&1)
        assert not any(sums)
        num=budget-distance(target,1<<61)
        assert num==d['numerator']
        if bit is not None:assert num<0
    d=rows[-1];cap=d['numerator']//d['denominator']
    assert cap==56622990
    gain=33/4*0.56*math.log2(cap/38669880)
    return dict(deletions_excluded=33,inputs=len(ids),margin_ceiling=cap,
         max_reduction_33_rotations_same_T=gain,max_score_gain_q36=36*gain,
         sha256=hashlib.sha256((HERE/'phase_certificate.json').read_bytes()).hexdigest())
if __name__=='__main__':print(json.dumps(run(),indent=2))
