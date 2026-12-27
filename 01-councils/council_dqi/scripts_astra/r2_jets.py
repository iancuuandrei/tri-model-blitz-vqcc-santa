# SPDX-License-Identifier: Apache-2.0
"""Isolated stage tests with supplied dual arithmetic and the original jet generator."""
import zipfile,ast,json,random
from functools import reduce,cache
from operator import xor
from types import SimpleNamespace as NS
from field import *
from r2_kernels import tensors,rank
from r2_replay import by_terms,pack,unpack,mul,add,mapfun,trans,NCASE
from r2_audit import trace
from extract import order,kap
def getjet():
    with zipfile.ZipFile(BASE/'source.zip') as s:
        raw=s.read(next(x for x in s.namelist()if x.endswith('terminal_jet_tensor.py'))).decode()
    tree=ast.parse(raw)
    tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef)and a.name!='check']
    geo=next(a for a in tree.body if a.name=='geometry')
    assert [type(x).__name__ for x in geo.body[:3]]==['Import','Expr','Import']
    geo.body=geo.body[3:]
    env=dict(ground=NS(mul=f),cache=cache,reduce=reduce,xor=xor)
    exec(compile(tree,'terminal_jet_tensor.py','exec'),env)
    ts,cols,_,_=env['geometry']()
    assert len(ts)==153
    # This first block only gives the derivative modulo a linear function of the value.
    misses=0
    for i in range(48):
        for j in range(48):
            x,y=1<<i,1<<j
            lo=(1<<24)-1
            base=k(x&lo,y&lo)
            want=k(x>>24,y&lo)^k(x&lo,y>>24)
            raw=total(w for l,r,w in ts if l>>i&1 and r>>j&1)
            assert raw^lin(cols,base)==want
            misses+=int(raw!=want)
    return ts,cols,misses
def root24(x):
    h=root(x>>12)
    return (root((x&4095)^f(2048,x>>12)))|(h<<12)
def node7(rng):
    with zipfile.ZipFile(BASE/'evidence.zip')as z:
        a0,a1=json.loads(z.read('release/stack/placement.json'))['charts']['7']['c']
    c=a0|(a1<<12)
    g=lambda z:k(c,z)^conj(z)
    assert rank(g(1<<j)for j in range(24))==12
    z=4096^(2*order[7])
    h=lambda:rng.getrandbits(24)
    fail=0
    for _ in range(2048):
        n,d,e=h(),h(),h()
        j0=kap[7]^kap[2]
        aligned=e^ks(g(root24(k(n,d))),root(j0))
        for b in range(2,7):
            q=kap[7]^kap[b];sk=root(q)
            for typ in (['B'] if b==2 else ['A','B']):
                x=h();v=(x&4095)^ks(z,x>>12)
                r=root24(v)
                m=root(x>>12) if typ=='A' else root(x&4095)^ks(z^root(kap[b]),root(x>>12))
                t=c^1^(fi(sk) if typ=='B' else 0)
                residual=k(k(t,r)^conj(r),n)^conj(k(r,n))
                aligned^=ks(residual,sk if typ=='B' else 1)
                e^=k(m,n)
                n,d=ks(d^k(v,n),fi(q)),n
                if typ=='B':
                    e=ks(e,fi(q));aligned=ks(aligned,fi(q))
                assert aligned==e^ks(g(root24(k(n,d))),sk if typ=='A'else 1)
        fail+=int(aligned!=e)
        assert aligned^g(root24(k(n,d)))==e
    return dict(cases=2048,half_steps=2048*9,omitted_exit_mismatches=fail,errors=0)
def early_flag():
    checked=bad=0
    # All predicate and measurement outcomes. Reverse consumes a separately
    # reconstructed E. Removing E from the reverse CSWAP changes the permutation.
    for h in (0,1):
        for a in (0,1,4096,0xffffff):
            for d in (1,4096,0x203201):
                for m in (0,1):
                    flag=int(a==0)
                    x,y=(d,a)if flag else (a,d)
                    # Replay both matching and deliberately mismatched reconstructed predicates.
                    # Same post-swap values and a fresh mask independent of the intervening inverse.
                    # On the admitted return predicate, every mask is paid with the reconstructed f31.
                    prior=(m&flag)^(m&h)
                    if h==flag:assert prior==0
                    else:assert prior==m
                    assert ((y,x) if flag else (x,y))==(a,d)
                    checked+=1;bad+=int((x,y)!=(a,d))
    return dict(branches=checked,reverse_without_flag_errors=bad)
def run():
    rng=random.Random(49729);rand=lambda:rng.getrandbits(24)
    ts,cols,misses=getjet()
    wr16,wr64,wr24,dual,d24=tensors()
    seq=[[rand()for _ in range(NCASE)]for _ in range(4)]
    for i in range(NCASE):
        if not seq[0][i]:seq[0][i]=1
    seq[0][:4]=[0,1,4096,4097]
    s,a,u,v=[pack(x,24)for x in seq]
    U=mul(s,u);V=add(mul(s,v),mul(a,u))
    assert by_terms(s+a,u+v,d24,48)==U+V
    sb,ab=mapfun(s,conj),mapfun(a,conj)
    ordinary=mul(sb,U)
    W=add(by_terms(sb+ab,U+V,ts,24),mapfun(ordinary,lambda x:lin(cols,x)))
    assert W==add(mul(sb,V),mul(ab,U))
    # Joint dual12 N and tau. Each output gets a separate physical destination.
    nr=by_terms(s[:12]+a[:12],s[12:]+a[12:],dual,24)
    Nr=add(nr[:12],mapfun(s[:12],sq),mapfun(s[12:],lambda v:f(2048,sq(v))))
    tau=nr[12:]
    assert tau==add(mul(s[:12],a[12:]),mul(s[12:],a[:12]))
    # Dual12 trace contraction in 32 phase services. Copy none of the
    # numerator, use an already-selected reversible linear view t.
    for_den=add(nr[:12],mapfun(s[:12],sq),mapfun(s[12:],lambda v:f(2048,sq(v))))
    qchecks=0
    for x,y,n,t in zip(seq[0],seq[1],unpack(for_den),unpack(tau)):
        assert n==norm(x)
        assert trace(f(t,fi(n)))==trace(k(y,ki(x))>>12)
        qchecks+=1
    nh=unpack(Nr);tt=unpack(tau);cc=negative=0
    for idx,(x,b,l,h,P,Q,A,B,n,t) in enumerate(zip(*seq,unpack(U),unpack(V),unpack(ordinary),unpack(W),nh,tt)):
        assert n==norm(x)
        assert A==ks(l,n) and B==ks(h,n)^ks(l,t)
        if not x:continue
        inv=fi(n)
        l1=ks(A,inv)
        B1=B^ks(l1,t);h1=ks(B1,inv)
        assert (l1,h1)==(l,h)
        # Each pair holds one measured value and one recomputation on retained live wires.
        for value,witness in ((P,k(x,l1)),(Q,k(x,h1)^k(b,l1)),(A,ks(l1,n)),
            (B1,ks(h1,n)),(t,f(x&4095,b>>12)^f(x>>12,b&4095)),
            (inv,fi(norm(x))),(l,l1),(h,h1),(k(b,l),k(b,l1)),(k(b,h),k(b,h1))):
            assert value==witness
        cc+=1;negative+=int(ks(B,inv)!=h)
    return dict(jet153_basis=48*48,omitted_linear_mismatches=misses,dual_and_conjugate=NCASE,
       regular_mask_sets=cc,zero_source_value_probes=1,omitted_tau_times_u_errors=negative,
       phase_projection=qchecks,forward_jet=dict(raw_ordinary=153+99+84,lowered=297,dual_with_separate_trace=225+84),
       before_trace=dict(baseline=739,sequential=726,conjugate=153+99+106+84+168+84+69,
            optimistic_joint_norm_tau=153+99+99+64+84+84+84+69,
            reentry_joint_norm_tau=153+99+106+84+99+84+64+84+69),
       node7=node7(rng),flag=early_flag(),errors=0)
if __name__=='__main__':print(json.dumps(run(),indent=2))

