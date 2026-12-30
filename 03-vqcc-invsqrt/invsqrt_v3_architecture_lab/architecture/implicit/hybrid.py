"""Hybrid end-to-end simulation. Translation and decoder are integer
functions, not free gates. All other stages use physical wires and HMR.
"""
from gates9 import *
from compact_inverse import decode3
from parity import rule17,inverse_parity_shift,bit1
import close as impl
from functools import lru_cache

def inverse_shift(R,z,d):
    # v = 4*a - sign(z)*t. Because |t|<=19, the bin of a is one
    # of at most two neighbors of the provisional half bin.
    v=(R>>1)+((3*z*z+64)>>7)-4*d
    h=(v+2048)>>6
    m=np.minimum(np.abs(z)>>3,31)
    q=(d-256)>>4
    left=np.clip((h-1)>>1,0,31)
    right=np.clip((h+1)>>1,0,31)
    # Adjacent values of the offline rule differ by at most five.
    # An offline midpoint gives error <=3, below half a step (4).
    approx=(rule()[m,left,q]+rule()[m,right,q])>>1
    return 2*((v+np.sign(z)*approx)>>3)+1

def numeric9(x,tbl=None):
    k,n,q,d,g=inputx(x)
    D=first9(g,d,tbl=tbl)
    p=second(D,d)
    u=(2*p+1)^np.array([0,1,3],np.int64)[np.maximum(0,k-7)]
    y,r=main(q,u)
    return k,q,p,u,y,r

def outside(tbl=None):
    # Build the actual post-divider gates anew for the new q,U,y values.
    delta=json.loads((ROOT/'domain9.json').read_text())['angles_delta']
    coeff=dict(impl.coeff,angles=[(1<<(28+i))+a for i,a in enumerate(delta)])
    c=Tape(36);c.variant='root'
    c.tag('RECOVER3')
    c.alloc(12);c.free_([0])
    D=[3]+list(range(4,13))+[14]+list(range(26,34))
    erased=[1,2,13]
    at=len(c.ops)
    debt=[c.hmr(w) for w in erased]
    c.install(at,lambda:[c.z(q,b) for q,b in zip(erased,debt)])
    c.free_(erased)
    old,old_coeff=impl.numeric,impl.coeff
    impl.numeric=lambda x:numeric9(x,tbl)
    impl.coeff=coeff
    impl.classes.cache_clear()
    try:
        P=impl.second_stage(c,D[:])
        U=impl.seed(c,P)
        reg,finish=impl.W.top(c,U,V,F[:3],coeff)
        undo=c.rev(c.ops)
        ep=impl.end(c,reg)
        finish()
        ledger=c.summary()
    finally:
        impl.numeric,impl.coeff=old,old_coeff
        impl.classes.cache_clear()
    c.ops.extend(undo)
    assert c.ops[-3:]==[('Z',q,b) for q,b in zip(erased,debt)]
    norm,back=impl.W.front(c)
    norm.append(('ANDE',22,25,26))
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(norm),c.toffolis_exp(back))]+ledger
    assert sum(a+b for _,_,_,a,b in ledger)==c.toffolis_exp()+c.toffolis_exp(norm)+c.toffolis_exp(back)
    return c,norm,back,ledger,D,delta

def run(full=False,trim=False,parity=False):
    a,z,r=head9()
    b=tail10(trim)
    c,word=join(trim)
    tbl=rule17() if parity else None
    d,norm,back,st,D,delta=outside(tbl)
    low=Tape(36);low.tag('LOW1');low.alloc(12)
    if parity:bit1(low,word,V,1)
    assert D==word
    outside_cost=sum(u+v for _,_,_,u,v in st)
    measured=sum(t.toffolis_exp()+t.toffolis_exp(t.rev(t.ops)) for t in (a,b,c))
    assert outside_cost==987 and measured==(313.25 if trim else 318.125)
    print('outside',outside_cost,'linear and join',measured,flush=True)
    table=rule()
    assert np.abs(table).max()<=19 and np.abs(np.diff(table,axis=1)).max()<=5
    X=list(range(22));prefix=[14]+list(range(26,34))
    adj=[t.rev(t.ops) for t in (a,b,c)]
    count=N if full else 8192
    for start in range(0,count,32768):
        x=np.arange(start+1,min(start+32768,count)+1,dtype=np.int64)
        if not full:x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
        # Separate classical bit namespaces for these four gate generators.
        # The quantum state, angle and all phase signs are shared throughout.
        s=K.Sim(len(x),36,seed=start+401)
        spaces=[{} for _ in range(4)]
        def execute(index,ops):
            assert not s.stack
            s.bits=spaces[index]
            s.run(ops)
            assert not s.stack
        s.set_word(X,x)
        init=s.q.copy()
        execute(3,norm)
        assert not s.q[26:].any()
        execute(0,a.ops)
        d0=257+2*s.get_word(V,False)
        z0=2*s.get_word(z,True)+1
        old_a=s.get_word(r,True)
        # GAP 1. Change representations and translate the residual once.
        # The wire permutation is affine. The arithmetic is unpriced.
        new_R=8*(old_a+d0)-correction9(z0,old_a,d0,tbl)
        s.q[:15]=False;s.q[26:]=False
        s.set_word(range(14),new_R);s.set_word(prefix,z0>>1)
        execute(1,b.ops)
        execute(2,c.ops)
        before=s.get_word(D,True)
        assert np.array_equal(before,first9(inputx(x)[4],d0,tbl=tbl))
        execute(3,d.ops[:-3])
        assert not s.q[[0,1,2,13,34,35]].any()
        # GAP 2. Repay HMR with the three computed bits, not a saved copy.
        trans=s.get_word(D,True)
        div=257+2*s.get_word(V,False)
        sign,mid=decode3(trans,div,tbl=tbl)
        if parity:
            execute(3,low.ops)
            assert np.array_equal(s.q[1],(mid&1)!=0)
            s.set_word([2],mid>>1)
        else:
            s.set_word([1,2],mid)
        s.set_word([13],sign)
        execute(3,d.ops[-3:])
        execute(2,adj[2])
        execute(1,adj[1])
        # GAP 1 inverse. Use only the state available here.
        m=s.get_word(prefix,True)
        y=s.get_word(range(14),True)
        prev=(inverse_parity_shift if parity else inverse_shift)(y,2*m+1,257+2*s.get_word(V,False))
        assert np.array_equal(prev,old_a)
        s.q[:15]=False;s.q[26:]=False
        s.set_word(z,m);s.set_word(r,prev)
        execute(0,adj[0])
        execute(3,back)
        assert np.array_equal(init,s.q)
        k,q,p,U,Y,rem=numeric9(x,tbl)
        obs=observable(Y,k)
        expected=(obs.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
        for t,angle in enumerate(delta):expected+=(((obs>>t)&1)*angle).astype(np.uint64)
        diff=(s.ang+(s.sign.astype(np.uint64)<<63)-expected).view(np.int64)
        assert not diff.any(),(x[diff!=0][:5],diff[diff!=0][:5])
    result=dict(inputs=count,shots_per_input=1,arithmetic_and_sign_mismatches=0,
        outside=outside_cost,stages=st,linear_including_join=measured,
        missing=['SHIFT forward and its inverse','decode3 gates before the three Z repairs'],
        scope='Hybrid, not an emitted submission',physical_width_of_emitted_blocks=36)
    if parity:
        assert trim and low.toffolis_exp()==6
        cert=json.loads((ROOT/'domain17.json').read_text())
        result.update(decoded_bit=low.toffolis_exp(),phase_cost=cert['phase_charge'],
            remaining=cert['strict_first_budget_at_36']-measured-low.toffolis_exp(),
            missing=['SHIFT forward and its inverse','decode sign and r[2] before Z repairs'])
    print(result,flush=True)
    dest='hybrid17.json' if parity else ('hybrid_trim.json' if trim else 'hybrid.json')
    if full:(ROOT/dest).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':run('--all' in sys.argv,'--trim' in sys.argv,'--parity' in sys.argv)

