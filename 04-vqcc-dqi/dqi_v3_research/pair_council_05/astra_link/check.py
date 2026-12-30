# SPDX-License-Identifier: Apache-2.0
r"""Run only with python -I -B ..\guard.py check.py from the assigned folder."""
from pathlib import Path
import sys, json, hashlib, time

import psutil
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
R4 = R/'pair_council_04'
R3 = R/'pair_council_03'
R2 = R/'pair_council_02'
# Keep the old public member module 'check' distinct from this script (__main__).
sys.path[:0] = [str(R2/'chair')]
from check import terms
sys.path.insert(0,str(HERE))
from bridge import vm, INV, Lower, verify_forms, mul, power

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def extra():
    rows = []
    rng = np.random.default_rng(53545)
    def enter(x,g):
        assert len(x)==len(g) and all(0<u<4096 for u in g)
        rows.append([0]*(35-len(x))+list(x)+[0]*(35-len(x))+list(g))
    def lag(x):
        g=[]
        for u in x:
            t=1
            for v in x:
                if u!=v:
                    t=mul(t,u^v)
            g.append(int(INV[t]))
        return g
    for k in range(36):
        for x in (list(range(1,k+1)),list(range(4096-k,4096))):
            enter(x,lag(x))
            enter(x,[4095]*k)
        for _ in range(3):
            x=sorted((rng.choice(4095,size=k,replace=False)+1).tolist())
            enter(x,rng.integers(1,4096,size=k).tolist())
    for k in (34,35):
        for h in range(1,k+1):
            # N=X^(k-h) on a full nonzero support, so the first jump is h.
            x=list(range(1,k+1))
            enter(x,[mul(power(u,k-h),v) for u,v in zip(x,lag(x))])
    for t in (1,4088):
        x=[i for i in range(1,4096) if power(i,35)==t]
        assert len(x)==35
        enter(x,lag(x))
    return np.array(rows,dtype=np.uint16)

def rational(rows,skip=0):
    # Independent padded denominator and numerator by adding partial fractions.
    d = [np.ones(len(rows),np.uint16)]
    f = [np.zeros(len(rows),np.uint16)]
    zero = np.zeros(len(rows),np.uint16)
    for j in range(34,skip-1,-1):
        a,b = rows[:,j],rows[:,35+j]
        f = [vm(a,v)^u^vm(b,c) for v,u,c in zip(f,[zero]+f,d)] + [zero]
        d = [vm(a,v)^u for v,u in zip(d+[zero],[zero]+d)]
    assert np.all(d[-1]==1) and not f[-1].any()
    return f[:-1],d[:-1]

def moments(rows):
    x=rows[:,:35]
    t=rows[:,35:].copy()
    s=[]
    for i in range(70):
        s.append(np.bitwise_xor.reduce(t,axis=1))
        t=vm(x,t)
    return s

def numbers(m):
    return dict(T=sum(m.t.values()),peak_Q=840+m.peak,aux=m.peak,HMR=0,
                categories=dict(sorted(m.t.items())),steps=m.steps)

def test_h(rows):
    primitive=verify_forms()
    f,d=rational(rows)
    sy=moments(rows)
    w=Lower(sy)
    w.walk()
    assert np.array_equal(w.w[::2],f[::-1])
    assert np.array_equal(w.w[1::2],d[::-1])
    joint=numbers(w)
    w.low(list(range(0,70,2)),False)
    assert np.array_equal(w.w[::2],sy[:35])
    assert np.array_equal(w.w[1::2],d[::-1])
    direct=numbers(w)
    intermediate=np.stack(w.w,axis=1)
    # Fresh state, no history from the forward computation.
    v=Lower(intermediate.T)
    v.low(list(range(0,70,2)),True)
    assert np.array_equal(v.w[::2],f[::-1])
    inv=Lower(v.w)
    inv.walk(True)
    assert np.array_equal(inv.w,sy)
    assert numbers(inv)==joint
    v.walk(True)
    assert numbers(v)==direct
    assert np.array_equal(v.w,sy)
    assert joint['peak_Q']==direct['peak_Q']==876
    # In-place extension on arbitrary inputs, including a zero first half.
    more=np.random.default_rng(1701).integers(0,4096,size=(70,37),dtype=np.uint16)
    for j in range(36):
        more[:j,j]=0
    z=Lower(more)
    z.walk()
    z.walk(True)
    assert np.array_equal(z.w,more)
    # Fixed scalar transfers alone already exceed the joint budget.
    assert joint['categories']['series.transfer']==120*35**2
    assert joint['categories']['merge.transfer']==120*(35*34//2)
    return dict(scope='Fixed coherent schedule, word-level arithmetic replay, checked local tensors. No 100k bit replay for H.',
                tests=len(rows),unpromised=len(more[0]),sha_pairs=digest(rows),
                sha_S=digest(np.stack(sy,axis=1)),sha_ND=digest(np.stack(f+d,axis=1)),
                sha_lowD=digest(np.stack(sy[:35]+d,axis=1)),value_errors=0,restoration_errors=0,
                primitives=primitive,joint_per_direction=joint,lowD_per_direction=direct)

def run():
    start=time.monotonic()
    print('Running deterministic local checks',flush=True)
    import witness
    rows=extra()
    w=witness.result()
    w['weighted']=witness.weighted_certificate()
    print('PHASE',w,flush=True)
    a=test_h(rows)
    print('H',a,'seconds',round(time.monotonic()-start,2),flush=True)
    # Chair handles R5 weighted gate runs. Only link the price and the weight.
    p={}
    for mode,cost in [('sp',168102),('ab',166618)]:
        known=a['joint_per_direction']['T']*2+cost
        p[mode]=dict(chair_snapshot=cost,subtotal_with_H_no_selectors=known,
                     remaining_T_for_alternative_H_and_selectors=290e9/1.1912604648115832/876**2-cost)
    paths=[HERE/name for name in ('check.py','bridge.py','witness.py')]
    sources=paths+[R4/'astra_division'/'check.py',R4/'chair'/'q2chain.py',R4/'receipts'/'q2chain.json',
                   R2/'chair'/'boolean.py',R2/'chair'/'retain.py',R2/'chair'/'check.py']
    rec=dict(SPDX_License_Identifier='Apache-2.0',
             VERIFIED=dict(H=a,phase_obstruction=w),
             PROJECTED=dict(conditional=p,global_T=None,global_Q=None,score=None,build=False,
                 warning='Full H counted by reversible macro schedules, not a weighted bit-level test. 32 selector calls missing. No full integration.'),
             CERTIFIED=None,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
             hashes={str(s.relative_to(R)):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
             runtime_s=round(time.monotonic()-start,3))
    assert rec['peak_RSS_bytes']<400_000_000
    (HERE/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
    print('DONE',[(m,t['subtotal_with_H_no_selectors']) for m,t in p.items()],rec['runtime_s'],flush=True)

if __name__=='__main__':
    run()

