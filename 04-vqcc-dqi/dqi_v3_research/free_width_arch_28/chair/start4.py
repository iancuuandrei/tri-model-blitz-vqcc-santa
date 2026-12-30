# SPDX-License-Identifier: Apache-2.0
"""Real first four coordinates of reversed, Frobenius-twisted input.
Uses R14's four-coefficient rule, with R23's narrow self-contained
reciprocal when a skip bit must remain live. A new prepared suffix is
used for the integrated test only; the isolation test starts from raw S.
"""
from conjugate import *
import head
from head import zero,both,conjugated,flip,lift24,tensor,mul_digit,pt
from pair import cswap
from orientation import j
qfile=LAB/'free_width_arch_23'/'neon_local'/'check.py'
assert digest(qfile)=='8237effe49d210cdfdcd03cb2052f95d198f7cfef9a1a03fe746e8be764ee993'
spec=importlib.util.spec_from_file_location('dqi28_qa',qfile)
N=importlib.util.module_from_spec(spec);spec.loader.exec_module(N)
def invert_local(s,a,rest,mark=None):
    if rest>=2:return flip(s,a,mark)
    N.inv24_inplace(s,a)
    return ()
def fused(s,a,b,c):s.emit_bipartite(both(a),both(b),both(c),tensor())

def correct1(s,a,b,c):
    lift24(s,b,False);fused(s,a,b,c);lift24(s,b,True)

def correct2(s,a,b,d,mask=None):
    y=s.alloc(24);t=[y[:12],y[12:]]
    lift24(s,a,False)
    fused(s,a,b,t)
    lift24(s,b,False);fused(s,t,b,d);lift24(s,b,True)
    if mask is None:
        h=s.hmr(y)
        s.pay_bipartite_hmr(both(a),both(b),h,tensor());s.settle(h)
    else:
        for i,j in zip(both(b),y,strict=True):s.ccx(mask,i,j)
        s.swap(y,both(b));h=s.hmr(y)
    lift24(s,a,True)
    if mask is not None:return h

def all_divide(s,c,tail):
    # All coordinates divide by the same nonzero c. Combine the two
    # measurement families with the original scale before clearing it.
    items=[]
    for z in tail:
        h=mul_digit(s,c,z,True)
        items.append((z,(h[:12],h[12:]),False,True))
    pt.narrow(s,c,items,False)

def round_digit(s,v,back,stash):
    a=v[0];rest=v[1:];k=len(rest)
    if not back:
        stash['head']=invert_local(s,a,k)
    if not k:
        if back:invert_local(s,a,k,stash.pop('head'))
        return
    b=rest[0]
    z=s.alloc(1);zero(s,both(a),z)
    if not back:
        if k>=2:correct1(s,a,b,v[2])
        debts=[]
        if k==3:debts.append(correct2(s,a,b,v[3],z))
        s.cx(z,a[0][0]);lift24(s,a,False)
        for x in rest[int(k==3):]:debts.append(mul_digit(s,a,x,False))
        lift24(s,a,True);s.cx(z,a[0][0])
        conjugated(s,a,b)
        stash['rows']=debts
    else:
        conjugated(s,a,b)
        s.cx(z,a[0][0]);lift24(s,a,False)
        all_divide(s,a,rest)
        for h,x in zip(stash.pop('rows'),rest,strict=True):pt.pay(s,h,both(x))
        lift24(s,a,True);s.cx(z,a[0][0])
        if k==3:correct2(s,a,b,v[3])
        if k>=2:correct1(s,a,b,v[2])
    zero(s,both(a),z);s.release(z)
    if back:invert_local(s,a,k,stash.pop('head'))

def skipflag(s,left,mid,f):
    v=s.alloc(1);zero(s,both(left),v)
    s.cx(v,f);zero(s,both(mid),f,v)
    zero(s,both(left),v);s.release(v)

def adjust_special(s,b,c,d,control):
    conjugated(s,c,b)
    for x,y in zip(both(b),both(d),strict=True):s.ccx(control,x,y)
    conjugated(s,c,b)

def four(s,w,ds,back):
    v=[w[i:i+2] for i in range(0,8,2)]
    a,b,c,d=v;led=[]
    for i in (range(3,-1,-1) if back else range(4)):
        t=s.t_count()
        book=ds.pop(i) if back else {}
        if i>=2:
            fresh=s.alloc(1)
            skipflag(s,v[i-2],v[i-1],fresh)
            if i==2 and back:adjust_special(s,b,c,d,fresh)
            cswap(s,fresh,both(v[i-2]),both(v[i]))
        round_digit(s,v[i:],back,book)
        if i>=2:
            cswap(s,fresh,both(v[i-2]),both(v[i]))
            if i==2 and not back:adjust_special(s,b,c,d,fresh)
            skipflag(s,v[i-2],v[i-1],fresh)
            s.release(fresh)
        if back:assert not book
        else:ds[i]=book
        led.append(s.t_count()-t)
    return led[::-1] if back else led


def partial(t,raw):
    u=t.copy()
    for start in range(0,len(u),2048):
        ix=slice(start,start+2048)
        v=A.sq(raw[ix].T[::-1].astype(np.int32))
        u[ix,:8]=A.br.change(A.br.basis('input',70)[:8],v).T
    return u
def raw_four(quick):
    # Test the entire source, including irregular earlier tape prefixes.
    _,src,oracle,sup=witness(quick)
    del oracle,_
    n=len(src)
    if quick:src=src[::8].copy();n=len(src)
    expected=np.empty_like(src);jumps=0
    for start in range(0,n,2048):
        ix=slice(start,start+2048)
        raw=A.sq(src[ix].T[::-1].astype(np.int32))
        u=A.br.change(A.br.basis('input',70),raw)
        t,_,_=A.ref.all_digits(raw)
        jumps+=int(((t[0]|t[1])==0).sum())
        u[:8]=t[:8];expected[ix]=u.T
    s=g.ExactGateSim(pack(src.T),n,36,840);before=s.v.copy()
    regs=[list(range(12*i,12*(i+1))) for i in reversed(range(70))]
    sqrt_words(s,regs,True);head.to_jet(s,regs,False)
    book={};f=four(s,regs,book,False)
    compare(s,regs,expected)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    b=four(s,regs,book,True)
    head.to_jet(s,regs,True);sqrt_words(s,regs)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(raw_sha=sha(src),output_sha=sha(expected),forward_positions=f,reverse_positions=b,
        pending=pending,total_T=s.t_count(),first_coefficient_zero=jumps)
    print('VERIFIED from raw',n,f,b,s.t_count(),s.peak,pending,s.hmr_checked_lanes,flush=True)
    return rec
if __name__=='__main__':
    finish('start4',raw_four('--fast' in sys.argv),scope='Only the first 4 q digits from raw reversed moments. The 31 higher input series coefficients are untouched by the nonlinear stage.')
