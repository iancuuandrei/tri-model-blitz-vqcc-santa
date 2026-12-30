# SPDX-License-Identifier: Apache-2.0
"""A complete one-degree update of all 70 words in the single-residual system.
If rho=0 the program is an exact identity, leaving the packet for look-ahead.
TestSim and linear Vandermonde routines retain the notices of round 01."""
from base import *
from sweep import push
from pivot import TestSim,bitpack,inv_into,zero,xorprod,payprod,add,g
from chart import equal,hold,vdm,powrow,axpy
from functools import cache
def mask(sim,c,reg):
    z=sim.alloc(12)
    for i,j in zip(reg,z):sim.ccx(c,i,j)
    def finish():
        ms=sim.hmr(z)
        for a,b in zip(ms,reg):sim.pay_cz(a,c,b)
        sim.settle(ms)
    return z,finish
def scale(sim,r,inv,x,divide):
    y=sim.alloc(12)
    xorprod(sim,inv if divide else r,x,y)
    sim.swap(x,y)
    ms=sim.hmr(y)
    payprod(sim,r if divide else inv,x,ms)
    sim.settle(ms)
def orient(sim,c,r,w,D,V,back):
    # c=1 exactly for a valid degree-one crossing. V initially stores Q.
    def adjust():
        add(sim,D[0],w)
        t,done=mask(sim,c,w)
        for i,x in enumerate(V):
            if i+1<len(D):
                for a,b in zip(D[i+1],x):sim.ccx(c,a,b)
            xorprod(sim,t,D[i],x)
        done();add(sim,D[0],w)
    if back:adjust()
    # rho* = rho on the selected subspace, 1 for the bypass.
    sim.x(c);sim.cx(c,r[0]);sim.x(c)
    ri,done=inv_into(sim,r)
    scale(sim,r,ri,w,not back)
    for x in V:scale(sim,r,ri,x,back)
    done()
    sim.x(c);sim.cx(c,r[0]);sim.x(c)
    if not back:adjust()
@cache
def schedule(n,protect=0):
    # Charge one full basis expansion per cross. The prefix is left unchanged.
    if n<=max(1,protect):return 0,0
    return min((schedule(i,protect)[0]+schedule(n-i,0)[0]+n-1,i) for i in range(max(1,protect),n))
def couple(sim,c,coeff,src,dst):
    # coeff is the truncated first subdiagonal and lower diagonals.
    # A missing coefficient is zero, never supplied on an auxiliary wire.
    n=len(src)+len(dst)-1
    R=coeff[:n]
    if not R:return
    for pt,row in enumerate(vdm(n)):
        lrow=row[:len(R)]
        if not any(lrow):continue
        l,a=hold(sim,R,lrow)
        r,b=hold(sim,src,powrow(pt,len(src))[::-1])
        out=powrow(pt,len(dst))
        def fan():
            for reg,v in zip(dst[1:],out[1:]):axpy(sim,dst[0],reg,v)
        fan()
        p,release=mask(sim,c,l)
        xorprod(sim,p,r,dst[0])
        release()
        fan();b();a()
def triangle(sim,c,coeff,x,inv=False,protect=0):
    _,i=schedule(len(x),protect)
    if not i:return
    if inv:triangle(sim,c,coeff,x[:i],True,protect)
    else:triangle(sim,c,coeff,x[i:])
    couple(sim,c,coeff,x[:i],x[i:])
    if inv:triangle(sim,c,coeff,x[i:],True)
    else:triangle(sim,c,coeff,x[:i],False,protect)
def step(sim,m,back):
    wires=[list(range(i*12,12*i+12)) for i in range(70)]
    D=wires[:m];V=wires[m:2*m];r,w,*H=wires[2*m:]
    ledger=collections.Counter()
    def f(tag,fun,*args):
        t=sim.t_count()
        fun(*args)
        ledger[tag]+=sim.t_count()-t
    c=sim.alloc(1)
    f('select',zero,sim,r,c);sim.x(c)
    if back:f('divide_D',triangle,sim,c,D,H,False)
    else:f('orient',orient,sim,c,r,w,D,V,False)
    def high():
        old=sim.alloc(12)
        xorprod(sim,r,w,old)
        triangle(sim,c,[w]+V,[r,old]+H,back,2)
        ms=sim.hmr(old);payprod(sim,r,w,ms);sim.settle(ms)
    f('multiply_A',high)
    if back:f('orient',orient,sim,c,r,w,D,V,True)
    else:f('divide_D',triangle,sim,c,D,H,True)
    sim.x(c);f('select',zero,sim,r,c);sim.release(c)
    sim.check_clean()
    return dict(ledger)
def expected(z,m):
    d=np.vstack((np.ones_like(z[:1]),z[:m])).astype(np.int32)
    q=z[m:2*m].astype(np.int32)
    e=z[2*m:].astype(np.int32)
    sel=e[0]!=0
    out=z.copy()
    if sel.any():
        a,b,v=push(d[:,sel],q[:,sel],e[:,sel],1)
        eq(mul(b,e[0,sel]),d[:,sel])
        out[:,sel]=np.vstack([d[1:,sel],a[2:],e[:1,sel],a[1:2],v])
    return out,sel
def test(z,m):
    out,sel=expected(z,m)
    sim=TestSim(z,43,840)
    q=[list(range(i*12,12*i+12)) for i in range(70)]
    original=sim.v.copy()
    f=step(sim,m,False);equal(sim,q,out)
    assert sim.t_count()==sum(f.values())
    ops=sim.ops.copy();masks=sim.next_mid;phase=0
    for i in range(1,840,11):phase^=sim.v[i];sim.z_ext(i,sim.one)
    after=sim.ops.copy()
    b=step(sim,m,True)
    assert f==b and sim.v==original and sim.phase==phase
    assert sim.ops-after==ops and sim.next_mid==2*masks
    assert sim.peak==883 and sim.hmr_checked_lanes==masks*2*z.shape[1]
    bypass=~sel
    terminal=~z[2*m:].any(axis=0)
    return dict(rows=z.shape[1],active=pop(sel),zero_tail=pop(terminal),larger_jump=pop(bypass&~terminal),
        peak_Q=sim.peak,parts_each=f,forward_T=sum(f.values()),return_T=sum(b.values()),ops_each=dict(ops),
        HMR_both=2*masks,HMR_coefficients=sim.hmr_checked_lanes,unpaid_peak=sim.hmr_peak,
        input_sha=fingerprint(z),output_sha=fingerprint(out),value_errors=0,phase_errors=0,dirty_scratch=0)
def frames(src,depths):
    out={m:[] for m in depths}
    for _,s in pieces(src):
        for ids,n,d,p1,q,e in packets(s):
            m=len(n)
            if m in out:out[m].append(np.vstack([d[1:],q,e]).astype(np.uint16))
    return {m:np.hstack(v) for m,v in out.items()}
def ledger():
    # Emit each public circuit on both nonzero and zero pivot values. They are
    # NOT conditioned by a free coherent degree, and chaining still costs a rebase.
    gen=np.random.default_rng(349819)
    rows=[]
    for m in range(17,35):
        z=gen.integers(0,4096,size=(70,64),dtype=np.uint16)
        z[2*m,::2]=0
        z[2*m:,::8]=0
        rows.append(test(z,m))
    return rows
def main():
    src=source()
    x=frames(small(src),[18,17]) if '--fast' not in sys.argv else frames(small(src),[18])
    y=frames(extras(),[18,17])
    local={};directed={}
    for m in (18,17):
        directed[m]=test(y[m],m)
        print('VERIFIED directed update',m,directed[m],flush=True)
        if m in x:local[m]=test(x[m],m)
    print('VERIFIED local update',local,flush=True)
    if '--fast' in sys.argv:return
    more=ledger()
    assert sum(o['rows'] for o in local.values())==102414
    assert sum(o['rows'] for o in directed.values())==325
    for m in (17,18):
        for z in local[m],directed[m]:
            assert z['ops_each']==more[m-17]['ops_each']
    total=2*sum(u['forward_T'] for u in more[1:])
    print('PROJECTED separate m18..34',total)
    write('unit',dict(scope='One complete degree-one transition. Separate fixed dimensions for m=17 and m=18. E0=0 leaves all inputs unchanged. Written cofactor is scaled, not ready for a free second stage.',
          weighted=102400,historical=14,source_hash=sha(src),local=local,directed=directed,synthetic=more,
          local_HMR_checks=sum(a['HMR_coefficients'] for a in local.values())),
          dict(cost_regular_path_separate_T=total,grant_scale_and_routing=True,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
