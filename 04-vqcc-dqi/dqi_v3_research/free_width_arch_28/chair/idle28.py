# SPDX-License-Identifier: Apache-2.0
"""Fold the squarefree factor into idle continuant columns. Modified from
R13/first_column.py. The reverse route no longer keeps a flag over the
reciprocal tower, by the zero extension mechanism of R16/right.py.
"""
from pair_scan import *
from first_column import first_clock,split,evalmul,both,zero,adjustment,mul_digit,pt
from chart import equal
@cache
def family():
    # The old factor with delta=2048 would make a nonempty prefix
    # invisible to the stop test modulo q. Use its immediate neighbour.
    layers=[dict(t) for t in A.build_padding_family()]
    assert layers[0]['quads']==(2048,)
    layers[0].update(signature_delta=2049,quads=(2049,),poly=(2049,1,1))
    seen=set(D)|{2048}
    for l in layers:
        p=[1]
        for c in l['quads']:
            assert c not in seen and A.gf_trace(c)==1
            seen.add(c);p=A.poly_mul_scalar(p,[c,1,1])
        assert tuple(p)==l['poly']
    return tuple(layers)
@cache
def idle(m,squared=False):
    p=[0,1] if m&1 else [1]
    for layer in (A.build_padding_family() if squared else family()):
        if m>>(layer['k']+1)&1:p=A.poly_mul_scalar(p,layer['poly'])
    if squared:p=[M.mul(c,c) for c in p]
    assert len(p)==m+1 and p[-1]==1 and A.poly_mod_quad_vec(np.array(p,np.int32)[:,None],2048).any()
    return tuple((i,b) for i,a in enumerate(p) for b in range(12) if a>>b&1)
def toggle(s,controls,x):
    # Conjugate a single XOR [controls=0] by a binary fanout. The
    # target's previous value is arbitrary, so do both fanouts.
    t=x[-1][0]
    def fan():
        for i,k in idle(len(x)-1,getattr(s,"sq_idle_family",False)):
            if x[i][k]!=t:s.cx(t,x[i][k])
    fan();zero(s,controls,t);fan()
def ascend(s,d,B,G):
    toggle(s,both(d),B)
    a=s.alloc(24);A0=[a[:12],a[12:]]+G
    split(s,A0,True);evalmul(s,d,B,A0,False)
    s.swap(a,both(d));debt=s.hmr(a)
    split(s,B);toggle(s,both(B[:2]),d+G);split(s,B,True)
    return debt
def descend(s,d,B,G,debt):
    m=len(G);A0=d+G
    split(s,B);unit=B[:2]
    toggle(s,both(unit),A0)
    split(s,A0)
    for row,t in zip(adjustment(m),G,strict=True):
        for v,x in zip(row,d,strict=True):
            if v:axpy(s,x,t,v)
    h=mul_digit(s,unit,d,True)
    pt.narrow(s,unit,[(d,(h[:12],h[12:]),False,True)],False)
    pt.pay(s,debt,both(d));split(s,B,True)
    toggle(s,both(d),B)
    evalmul(s,d,B,G,True)
def synth(s,regs,expected=None):
    pending_at_start=len(s.hmr_targets)
    e=s.alloc(12);s.x(e[0])
    B,G=[e],[];debt=[]
    for m in range(35):
        d=regs[68-2*m:70-2*m]
        start=s.t_count()
        if m:
            h=ascend(s,d,B,G)
            assert s.t_count()-start==46+42*(m+2)
        else:
            first_clock(s,d,B,False);h=[]
            assert s.t_count()-start==34
        debt.append((d,B,G,h))
        B,G=d+G,B
        no_scratch(s)
    assert len(B)==36 and len(G)==35
    assert len(s.hmr_targets)==pending_at_start+34*24
    return B+G,(e,debt),0


def undo(s,regs,stash):
    e,debt=stash
    for m in range(34,-1,-1):
        d,B,G,h=debt[m]
        start=s.t_count()
        if m:
            descend(s,d,B,G,h)
            assert s.t_count()-start==46+42*m+372
        else:first_clock(s,d,B,True)
        no_scratch(s)
    s.x(e[0]);s.release(e)
    return 0


def idle_tests(q,squared=False):
    rng=np.random.default_rng(763013);size=2 if q else 128
    t=np.zeros((70,36*size),np.int32)
    for m in range(1,36):
        y=rng.integers(1,1<<24,(m,size),dtype=np.int32)
        y[:,0]=1;y[:,1]=4096
        t[:2*m:2,m*size:(m+1)*size]=y&4095
        t[1:2*m:2,m*size:(m+1)*size]=y>>12
    d,p=placed.synth_word(t)
    # Arbitrary synthetic digits can have a locator with an extra X
    # factor. Use the actual number of idle clocks for this oracle only.
    expected=np.zeros_like(np.vstack((d,p)))
    for m in range(36):
        h=35-m;k=slice(m*size,(m+1)*size)
        poly=np.zeros((h+1,1),np.int32)
        for i,b in idle(h,squared):poly[i,0]^=1<<b
        expected[:36,k]=A.prod_vec(poly,d[h:,k])
        if m:expected[36:,k]=A.prod_vec(poly,p[h:,k])
        assert not d[:h,k].any() and not p[:h,k].any()
    n=t.shape[1];s=g.ExactGateSim(pack(t),n,36,840);before=s.v.copy()
    regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s.sq_idle_family=squared
    out,stash,_=synth(s,regs);equal(s,out,expected)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    undo(s,regs,stash)
    v=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    v.update(input_sha=sha(t.T.astype(np.uint16)),output_sha=sha(expected.T.astype(np.uint16)),pending=pending)
    assert a==29444 and v['return_T']==39236 and s.peak==876
    print('VERIFIED all idle lengths',n,s.peak,s.t_count(),flush=True)
    return v
def smoke():
    v=idle_tests('--fast' in sys.argv)
    finish('prefix',v,scope='New column circuit on synthetic tapes with all 36 possible counts of inactive clocks.')
if __name__=='__main__':smoke()
