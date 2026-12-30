# SPDX-License-Identifier: Apache-2.0
"""R30. A uniform involution for simple and triple pivots.
Use the same principal-unit inverse, including for a forced 1. Its
two-step carry removes the need to multiplex a long tail or supply flags.
The word oracle and adversarial synthesis are not part of the circuit.
"""
from sparse30 import *
from start4 import N,head,conjugated,adjust_special
from pair import cswap

def checked(path,key,name):
    assert digest(path)==key
    sp=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
F=checked(R29/'max_frontier'/'check.py','b74db623ede1fbb38922a9f3fea2d64379abed95c41cca13ed83a308403e414b','dqi30_frac')
sys.path.insert(0,str(TRIAL.parent/'free_width_arch_17'/'chair'))
import ratio as rt
def high(p,i,empty):
    return p[i-2]&~p[i-1] if i>=2 else empty
def word_map(jets,back=False,broken=0):
    # Independent reference using Z=Y Z^2 for the unit inversion.
    a=jets.copy()
    empty=np.zeros(a.shape[-1],bool)
    p=[];z=[]
    def record(i):
        h=high(p,i,empty)
        p.append(~a[i].any(0)&~h)
        z.append(p[-1]|h)
    if back:
        for i in range(len(a)):record(i)
    for i in (reversed(range(len(a))) if back else range(len(a))):
        h=high(p,i,empty)
        def fix():
            if i>=2:
                if i+1<len(a) and broken!=3:a[i+1]^=(a[i-1]^F.bar(a[i]))*h
                if i+2<len(a) and broken!=4:a[i+2]^=F.bar(a[i-1])*h
        if not back:fix()
        if i>=2:
            a[i-2][:,h],a[i][:,h]=a[i][:,h],a[i-2][:,h]
        guard=~a[i].any(0)
        if back:assert np.array_equal(guard,z[i])
        def finish():
            if i+1<len(a):
                a[i+1]^=F.bar(a[i])
                if i and broken!=1:a[i+1,0]^=(~guard&z[i-1])
            if i+2<len(a) and i>=2 and broken!=2:a[i+2,0]^=(~guard&z[i-1]&z[i-2])
        if back:finish()
        a[i,0]^=guard
        a[i:]=F.inverse_half(a[i:],len(a)-i)
        a[i,0]^=guard
        if not back:finish()
        if i>=2:
            a[i-2][:,h],a[i][:,h]=a[i][:,h],a[i-2][:,h]
        if back:fix()
        else:record(i)
    return a
@cache
def linear_maps():
    return F.bases()

def directed30():
    # 3,943 artificial tapes include successive triples, top digit zero
    # or nonzero, a run ending exactly at 35 and all stopping lengths.
    tape=S.directed().astype(np.uint16)
    jets=F.Walk(tape,True).x
    raw=F.ROOT[F.lin(linear_maps()[1],jets.reshape(70,-1))][::-1].T.copy()
    real,idx,_=S.targeted_cases()
    other=stress(False,False)[2].astype(np.uint16)
    r=np.vstack([real,other])
    u=F.SQ[r[:,::-1].T]
    j=F.lin(linear_maps()[0],u).reshape(35,2,-1)
    target=F.reference(j)[0]
    return np.vstack([raw,r]),np.concatenate((jets,j),axis=2),np.concatenate((tape,target),axis=2)

def words():
    raw,x,t=directed30()
    F.equal(F.lin(linear_maps()[0],F.SQ[raw[:,::-1].T]).reshape(35,2,-1),x)
    F.equal(F.reference(x)[0],t)
    F.equal(word_map(x),t)
    F.equal(word_map(t,True),x)
    neg=[int(np.any(word_map(x,False,k)!=t,axis=(0,1)).sum()) for k in range(1,5)]
    assert min(neg)>0,neg
    print('VERIFIED word',len(raw),neg,rt.__file__,flush=True)
    return raw,t,neg

def norm_inverse(s,v,back=False):
    a=v[0]
    N.inv24_inplace(s,a)
    if len(v)==1:return
    def times_unit():
        items=[]
        for x in v[1:]:
            b=df.mul_digit(s,a,x,False)
            items.append((x,(b[:12],b[12:]),True,False))
        df.pt.narrow(s,a,items,False)
    times_unit()
    rt.inverse(s,[flat(x) for x in v],back)
    times_unit()

def pivot(s,v,p,i,back,ledger,kernel=None):
    a=v[i]
    def high_flag(j,q):
        if j>=2:
            b=p[j-1];s.x(b);s.ccx(p[j-2],b,q);s.x(b)
    def adjust():
        if i+1<len(v):adjust_special(s,v[i-1],a,v[i+1],k)
        if i+2<len(v):
            d=v[i-1];add(s,d[1],d[0])
            for x,y in zip(flat(d),flat(v[i+2]),strict=True):s.ccx(k,x,y)
            add(s,d[1],d[0])
    def carry():
        if i+1>=len(v):return
        conjugated(s,a,v[i+1])
        if not i:return
        # Temporarily replace older P by Z=P xor skip, then restore.
        s.x(z)
        high_flag(i-1,p[i-1])
        s.ccx(z,p[i-1],v[i+1][0][0])
        if i>=2 and i+2<len(v):
            high_flag(i-2,p[i-2])
            c=s.alloc(1);s.ccx(z,p[i-1],c)
            s.ccx(c,p[i-2],v[i+2][0][0])
            and_pay(s,s.hmr(c),z,p[i-1])
            high_flag(i-2,p[i-2])
        high_flag(i-1,p[i-1]);s.x(z)
    z=p[i]
    if i>=2:
        k=s.alloc(1);high_flag(i,k)
        if not back:adjust()
        cswap(s,k,flat(v[i-2]),flat(a));s.cx(k,z)
    if back:carry()
    s.cx(z,a[0][0])
    before=s.t_count()
    if kernel is None:norm_inverse(s,v[i:],back)
    else:kernel(s,v,p,i,back)
    ledger[i]=s.t_count()-before
    s.cx(z,a[0][0])
    if not back:carry()
    if i>=2:
        s.cx(k,z);cswap(s,k,flat(v[i-2]),flat(a))
        if back:adjust()
        high_flag(i,k);s.release(k)
    assert not s.hmr_targets and not s.hmr_paid

def transform(s,w,back=False,kernel=None):
    # At most 15 current flags, or 4 inherited and 11 current, plus
    # one high flag and a 24-wire self-cleaning arithmetic operation.
    v=[w[i:i+2] for i in range(0,70,2)]
    a=[flat(x) for x in v]
    t0=s.t_count()
    if not back:sqrt_words(s,w,True);head.to_jet(s,w,False)
    inv=[0]*35
    cuts=[(0,15),(15,26),(26,35)]
    p={}
    def mark(i):
        assert i not in p
        p[i]=s.alloc(1);raw_test(s,a,p,i)
    def erase(i):
        raw_test(s,a,p,i);s.release(p.pop(i))
    def save(i):
        for j in range(i):mark(j)
        for j in reversed(range(i-4)):erase(j)
    def restore(i):
        for j in range(i-4):mark(j)
        for j in reversed(range(i)):erase(j)
    for i,j in (reversed(cuts) if back else cuts):
        save(i)
        if back:
            for k in range(i,j):mark(k)
            for k in reversed(range(i,j)):
                pivot(s,v,p,k,True,inv,kernel)
                erase(k)
        else:
            for k in range(i,j):
                mark(k)
                pivot(s,v,p,k,False,inv,kernel)
            for k in reversed(range(i,j)):erase(k)
        restore(i)
        assert not p and s.live==840
        print('VERIFIED window',back,i,j,s.t_count()-t0,s.peak,flush=True)
    if back:head.to_jet(s,w,True);sqrt_words(s,w)
    total=s.t_count()-t0
    return dict(total_T=total,reciprocal=sum(inv),control=total-sum(inv),by_digit=inv)
def source_test():
    fast='--fast' in sys.argv
    raw,target,neg=words()
    t=target.reshape(70,-1).T
    if fast:
        raw=raw[::177].copy();t=t[::177].copy()
    n=len(raw);s=g.ExactGateSim(pack(raw.T),n,40,840)
    before=s.v.copy();reg=[list(range(i,i+12)) for i in reversed(range(0,840,12))]
    f=transform(s,reg);compare(s,reg,t)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();assert not s.hmr_targets
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    b=transform(s,reg,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(input_sha=sha(raw),output_sha=sha(t),forward=f,backward=b,negative_counts=neg,total_T=s.t_count())
    assert f==b and rec['peak_Q']==880
    print('VERIFIED gates',n,s.peak,f['reciprocal'],f['control'],s.t_count(),s.hmr_checked_lanes,flush=True)
    save30('source30',rec,'Isolated on structural tape preimages and directed raw cases. Full weighted data are tested in the connected route.')
if __name__=='__main__':source_test()
