# SPDX-License-Identifier: Apache-2.0
"""Physical in-place reflection synthesis, every HMR bit checked.
Communication with the earlier and later stages is explicitly unpriced.
"""
from mirror70 import *
from pivot import g,inv_into,xorprod,payprod,add
from chart import pack,equal
def pair(s,t,a,b):
    # This map is its own inverse. Both coefficients receive t(a+b).
    add(s,a,b)
    xorprod(s,t,b,a)
    add(s,a,b)
def endpoint(s,w):
    # p_0 = 1+sum of coefficients 1..n. The inner pairs preserve this sum.
    for a in w[1:]:add(s,a,w[0])
    s.x(w[0][0])
def body(s,regs,back,debts):
    costs=[]
    for n in (range(69,0,-1) if back else range(1,70)):
        t=regs[n];w=regs[:n];start=s.t_count()
        def sweep():
            for i in range(n//2):
                pair(s,t,w[i],w[n-1-i])
        if not back:sweep()
        endpoint(s,w)
        if back:
            p,done=inv_into(s,w[0])
            fresh=s.alloc(12)
            xorprod(s,p,t,fresh)
            s.swap(t,fresh)
            ms=s.hmr(fresh)
            payprod(s,t,w[0],ms);s.settle(ms)
            done()
            restore=debts.pop(n)
            for bit,r in zip(t,restore):s.pay_z(r,bit)
            s.settle(restore)
        else:
            fresh=s.alloc(12)
            xorprod(s,w[0],t,fresh)
            s.swap(t,fresh)
            debts[n]=s.hmr(fresh)
        endpoint(s,w)
        if back:sweep()
        cost=s.t_count()-start
        assert cost==(n//2+1)*42+66*int(back)
        costs.append(cost)
    return costs
def closed(t,expected,slots):
    n=t.shape[1];r=[list(range(12*i,12*i+12)) for i in range(70)]
    s=g.ExactGateSim(pack(t),n,slots,840)
    before=s.v.copy()
    debt={}
    left=body(s,r,False,debt)
    equal(s,r,expected)
    assert len(s.hmr_targets)==69*12 and len(debt)==69 and s.live==840
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    right=body(s,r,True,debt)
    assert not debt
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert sum(left)==a and sum(right)==s.t_count()-a
    assert a==52878 and s.t_count()==110310
    rec.update(pending_at_phase=mid,hash_fwd=sha(expected),hash_input=sha(t),physical_persistent=840)
    print('VERIFIED',n,rec['peak_Q'],a,s.t_count()-a,rec['sign_lane_pairs'],flush=True)
    return rec
def main():
    check7()
    q='--fast' in sys.argv
    src=data6()
    if q:src=src[-104:]
    n=len(src)
    t=np.zeros((70,n),np.uint16);p=np.zeros_like(t)
    lengths=np.zeros(n,np.uint16)
    for pos,u in pieces(src,4096):
        m,f,v=actual(u[:70])
        sl=slice(pos,pos+len(m))
        lengths[sl]=m;t[:,sl]=v;p[:,sl]=f[1:]
        assert not (v==1).any()
        assert (f[0]!=0).all() and (plus1(f,0)==1).all()
    r=closed(t,p,42)
    assert r['peak_Q']==882
    # Extra deterministic sequences outside the sampled moment distribution.
    count=160 if q else 4095
    rng=np.random.default_rng(952701)
    v=rng.integers(1,4096,(70,count),dtype=np.int32)^1
    v[0]=np.arange(1,count+1)^1
    f=homogeneous(count)
    for u in v:f=reflect(f,u)
    eq(coeffs(f),v)
    aux=closed(v,f[1:],42)
    if q:return
    hist=np.bincount(lengths,minlength=71)
    finish9('mirror_gates',dict(common=r,stress=aux,steps_histogram=hist.tolist(),first_failure_or_end=sha(lengths),
      scope='Only the reflection coefficients to polynomial boundary on 70 words and back, fixed padding by t=0. Stopped prefixes are not treated as decoded syndromes.'),
      dict(missing=['real-coefficient extraction','singular events','support length encoding',
        'conversion into a phase representation and Chien','end-to-end peak, HMR and net score'],
        total_T=None,peak_Q=None,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
