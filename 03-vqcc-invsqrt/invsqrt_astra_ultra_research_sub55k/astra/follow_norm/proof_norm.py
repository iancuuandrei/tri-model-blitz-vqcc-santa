"""Independent exact proof of the NORM-only reverse for every x and measurement record.

No QHDL or numerical model is needed for the signs. Each Python integer is a bit set
of inputs. Only the independently enumerated HMR values may control data. Every
other HMR is a symbolic variable, so all of its phase coefficients must vanish.
"""
from env_local import *
root = use_src(sys.argv[1])
from core import K, Tape, norm_root
import numpy as np
from itertools import product
from collections import Counter, defaultdict

def bits(a):
    return int.from_bytes(np.packbits(a,bitorder="little"),"little")

def prove():
    start = time.perf_counter()
    c=Tape(36)
    c.tag('NORM')
    F=norm_root.st_norm(c,list(range(22)))
    assert F==[22,23,25,29]
    assert c.free==[35,32,34,33,27,31,30,26,24,28]
    inv=c.rev(c.ops)
    control=set()
    hmr={o[2] for o in inv if o[0]=='HMR'}
    for o in inv:
        if o[0]=='PUSH':control.add(o[1])
        if o[0]=='CANDC':control.add(o[4])
        if o[0]=='BST0':control.update(o[1:])
    assert control<=hmr and len(control)==2 and c.fold_e_phase not in hmr
    scenarios=list(product(range(2),repeat=len(control)))
    tally=Counter()
    for lo in range(1,N+1,65536):
        x=np.arange(lo,min(lo+65536,N+1),dtype=np.int64)
        k=sum((x<4**i).astype(np.int64)for i in range(2,11))
        k[x<=3]=8
        w=x<<(2*k)
        for v,r in enumerate([4194301,1527887,1600561],1):w[x==v]=r
        expected=[bits((x>>i)&1) for i in range(22)]+[0]*14
        initial=[bits((w>>i)&1) for i in range(22)]+[0]*14
        for i,j in enumerate(F):initial[j]=bits((k>>i)&1)
        full=(1<<len(x))-1
        for v in scenarios:
            given=dict(zip(sorted(control),v))
            known={}
            debt=defaultdict(int)
            debt[c.fold_e_phase]=bits(k>=7)
            stack=[]
            q=list(initial)
            count=0
            for row,op in enumerate(inv):
                g=op[0]
                if g=='PUSH':
                    stack.append(known[op[1]])
                    continue
                if g=='POP':
                    stack.pop()
                    continue
                if not all(stack):continue
                if g=='HMR':
                    assert not stack
                    _,j,b=op
                    if b in given:
                        known[b]=given[b]
                        if known[b]:debt[None]^=q[j]
                    else:debt[b]^=q[j]
                    q[j]=0
                elif g=='BST0':
                    assert not stack
                    _,a,b=op
                    known[a]&=1-known[b]
                elif g in ('X','CX','CCX'):
                    if g=='CCX':
                        _,a,b,t=op
                        q[t]^=q[a]&q[b]
                        count+=1
                    elif g=='CX':
                        _,a,b,m=op
                        assert m is None
                        q[b]^=q[a]
                    else:
                        _,a,m=op
                        assert m is None
                        q[a]^=full
                elif g=='CSWAP':
                    _,z,a,b=op
                    y=q[z]&(q[a]^q[b])
                    q[a]^=y;q[b]^=y
                    count+=1
                elif g in ('ANDC','CANDC','ANDE'):
                    a,b,t=op[1:4]
                    z=q[a]&q[b]
                    if g=='CANDC' and not known[op[4]]:continue
                    assert q[t]==(z if g=='ANDE' else 0),(row,op)
                    q[t]^=z
                    count+=int(g!='ANDE')
                elif g in ('Z','CZ','CCZ'):
                    arity={'Z':1,'CZ':2,'CCZ':3}[g]
                    b=op[arity+1] if len(op)==arity+2 else None
                    if b in known:
                        if not known[b]:continue
                        b=None
                    val=full
                    for a in op[1:arity+1]:val &= q[a]
                    debt[b]^=val
                    # For non-control HMRs a conditioned CCZ costs 1/2.
                    if g=='CCZ':count+=1 if b is None else .5
                else:raise AssertionError(op)
            assert not stack and q==expected,(v,lo)
            assert all(a==0 for a in debt.values()),(v,lo,{b:n.bit_count()for b,n in debt.items()if n})
            tally[(v,count)]+=len(x)
    assert all(n==N for n in tally.values()) and len(tally)==4
    cost=sum(x[1] for x in tally)/4
    assert cost==c.toffolis_exp(inv)==42.75
    save(sys.argv[1]+'.symbolic.json',dict(
        status='PASS',domain=N,controls=sorted(control),
        controls_enumerated=len(scenarios),fixed_and_symbolic_sign_errors=0,clean_scratch=True,
        later_wire_pool=c.free,restored_inputs=N,phase_interface='[k>=7] * fold_e_phase',
        independent_temporary_AND_erasures=sum(o[0]=='ANDE' for o in inv),
        symbolic_HMRs_per_scenario=len(hmr-control),fold_id=c.fold_e_phase,
        reverse_products=cost,forward_products=c.toffolis_exp(),
        scenarios=[dict(bits=v,rows=n,mean_products=cost)for (v,cost),n in tally.items()],
        norm_sha256=digest(root/'vendor/norm_root.py'),seconds=time.perf_counter()-start))
if __name__=='__main__':prove()
