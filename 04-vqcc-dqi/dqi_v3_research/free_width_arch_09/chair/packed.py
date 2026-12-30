# SPDX-License-Identifier: Apache-2.0
"""Pack four true correction words into the consumed cofactor slots.
Inputs and outputs match the off-path-aware reference around each actual
remask gate. The weighted chart and routing are still word-level routines.
"""
from unified import *
from padded import ranges,unpack,finish,process,terminal,wire_layout,make,clear
from routed import order
from pivot import add,bitpack,g
from chart import pack,equal
from hybrid import tri

def room(a,w,p):
    # For p<4 there are exactly 4-p unavailable leading outputs. The
    # matching high A positions do not participate in the triangular part.
    for j in range(p,4):
        w[j],a[j+4]=a[j+4].copy(),w[j].copy()
def encode(a,b,e,k):
    m=len(b);h=k-m;n=2*k
    assert len(e)==2*h and not e[:h].any()
    ncol=a.shape[1];P=a[::-1]
    d=np.vstack((a,e[:h]))
    if m:
        u=psi(P,b[::-1],n)
        if h:u^=rem(sh(e[::-1],m),P)
    else:u=blank(0,ncol)
    ell=first(P)
    w=blank(k,ncol)
    for l,sl in groups(ell):
        x=u[:,sl].copy();p=m-l
        if l:
            G=P[l:,sl]
            lo=ag.solve(x[:l],G,l)
            x^=prod(G,lo)
            assert not x[:l].any()
            x[:l]=lo
        t=np.vstack((x[::-1],e[h:,sl]))
        y=d[:,sl].copy()
        assert not y[p+1:].any()
        room(y,t,p)
        d[:,sl]=y
        w[:,sl]=t
    return d,w,m-ell

def decode(d,w,m,actual):
    k=len(w);h=k-m
    ncol=d.shape[1]
    a=blank(m+1,ncol);Z=blank(m,ncol);e=blank(2*h,ncol)
    for p,sl in groups(actual):
        l=m-p
        x=d[:,sl].copy();t=w[:,sl].copy()
        assert not t[p:4].any()
        room(x,t,p)
        assert not x[p+1:].any() and x[p].all()
        a[:,sl]=x[:m+1]
        e[h:,sl]=t[m:]
        y=t[:m][::-1].copy()
        if l:
            v=y[:l].copy();y[:l]=0
            y^=prod(x[p::-1],v)
        Z[:,sl]=y
    if not m:return a,Z,e
    P=a[::-1]
    if h:Z^=rem(sh(e[::-1],m),P)
    b=psi(P,Z,2*k)[::-1]
    return a,b,e

def exchange(z,lev,deg,k,back):
    for sl,u in ranges(z[:,:2*k+1]):
        for m,ix in groups(lev[sl]):
            if not back:
                d,r,p=encode(*ag.decode(u[:,ix],m),k)
                deg[sl][ix]=p
                u[:,ix]=ag.encode(d,r,r[:0])
            else:
                d,r,_=ag.decode(u[:,ix],k)
                u[:,ix]=ag.encode(*decode(d,r,m,deg[sl][ix]))
        z[sl,:2*k+1]=u.T

def gates(z,lev,deg,k,back):
    n=len(z);words,_=wire_layout()
    a=words[:1]+words[1:2*k+1:2]
    w=words[2:2*k+1:2];v=words[2*k+1:2*k+5]
    assert np.all((deg>=0)&(deg<=lev)&(lev<=k))
    labels=bitpack(lev)[:6]+bitpack(deg)[:6]
    s=g.ExactGateSim(pack(z.T)+labels,n,24,864)
    start=sha(z)
    p=make(s,a[0],False)
    def band():tri(s,a[1:4],None,a[0],p,v,not back)
    if not back:band()
    for x,y in zip(w[:4],v,strict=True):add(s,x,y)
    if back:band()
    clear(s,a[0],p,False)
    y=unpack(s,v,n)
    for sl,u in ranges(z):
        d,r,x=ag.decode(u,k)
        src,dest=(y[sl].T,x[:4]) if back else (x[:4],y[sl].T)
        eq(series(d[:4],src,4)^r[:4],dest)
    z[:,2*k+1:2*k+5]=y
    equal(s,words,z.T);assert s.v[852:864]==labels
    data=finish(s,n,864)
    assert data['T']==480 and data['peak_Q']==888
    return dict(**data,input_sha=start,output_sha=sha(z),m_sha=sha(lev),p_sha=sha(deg),
                short=pop(deg<4),defective=pop(deg<lev),partial=pop(lev<k))

def terminal9(z,quick):
    hashes={}
    for name in (['fast'] if quick else ['weighted','directed','historical']):
        sl=slice(None) if quick else COHORTS[name]
        h=Hs('native','compact')
        for part,u in ranges(z[sl]):
            o=emit9(u)
            v,lev=recover9(o)
            eq(v,u);eq(lev,degree_code(u[1:]))
            base=padded_emit(u)
            support(o,base)
            for tag,x in zip(h.values(),(base,o)):tag.update(canonical_bytes(x))
            z[sl][part]=v.T
        hashes[name]=hexes(h)
        if not quick:
            assert hashes[name]['native']==rec7('chain')['VERIFIED']['cohorts'][name]['hashes']['D_K']
    return hashes,degree_code(z[:,1:].T).astype(np.int32)
def marker(z,lev,k):
    return sha(store_row(z,lev,np.zeros(len(z),bool),k,order(k),order(k)))
def stress9():
    rng=np.random.default_rng(907)
    total=0;bad=0;small=0
    for k in range(9,35,2):
        for m in range(k+1):
            n=m+1
            a=blank(n,n)
            for p in range(n):
                a[0,p]=rng.integers(1,4096)
                if p:a[p,p]=rng.integers(1,4096)
            b=blank(m,n)
            if m:b[-1]=rng.integers(1,4096,n)
            h=k-m
            e=blank(2*h,n);e[h:]=rng.integers(0,4096,(h,n))
            d,w,p=encode(a,b,e,k)
            for x,y in zip(decode(d,w,m,p),(a,b,e)):eq(x,y)
            if m:
                v=blank(m,n);v[-1]=I[b[-1]]
            else:v=b
            s=ag.solve(np.vstack((v,blank(m,n),e)),a,2*k)
            t=rng.integers(0,4096,(4,n))
            eq(series(a,np.vstack((s,t)),2*k+4)[-4:],series(d[:4],t,4)^w[:4])
            total+=n;small+=pop(p<4);bad+=pop(p<m)
    return dict(total=total,short=small,defective=bad)
def main():
    check7()
    q='--fast' in sys.argv
    src=data6()
    if q:src=src[-820:]
    z=np.ones((len(src),71),np.uint16);z[:,1:]=src[:,:70]
    lev=np.zeros(len(z),np.int32)
    stats=collections.Counter()
    process(z,lev,0,9,False,stats)
    tested=rec8('remask')['VERIFIED']
    rows={}
    def passage(k,back,level):
        before=sha(z[:,:2*k+1])
        deg=np.zeros(len(z),np.int32)
        exchange(z,level,deg,k,False)
        log=gates(z,level,deg,k,back)
        exchange(z,level,deg,k,True)
        assert before==sha(z[:,:2*k+1])
        print('VERIFIED',k,'back' if back else 'forward',log['short'],log['defective'],log['T'],flush=True)
        return log
    for k in range(9,35,2):
        g1=passage(k,False,lev)
        a=marker(z,lev,k)
        process(z,lev,k,k+2,False,stats)
        b=marker(z,lev,k+2)
        if not q:
            old=tested['sites'][str(k)]['piv_f']
            assert a==old['input_sha'] and b==old['output_sha']
        rows[k]=dict(direct=g1,core_input=a,core_output=b)
    hashes,deg=terminal9(z,q)
    eq(deg,lev)
    for k in range(33,8,-2):
        r=rows[k]
        assert marker(z,deg,k+2)==r['core_output']
        process(z,deg,k,k+2,True,stats)
        assert marker(z,deg,k)==r['core_input']
        g2=passage(k,True,deg)
        r['inverse']=g2;g1=r['direct']
        for field in ('m_sha','p_sha','short','defective','T','peak_Q'):assert g1[field]==g2[field]
        assert g1['input_sha']==g2['output_sha'] and g1['output_sha']==g2['input_sha']
    process(z,deg,0,9,True,stats)
    assert not deg.any() and (z[:,0]==1).all()
    eq(z[:,1:],src[:,:70])
    stress=stress9()
    print('VERIFIED stress',stress,flush=True)
    if q:return
    assert stats==tested['jumps']
    test=[g[s] for g in rows.values() for s in ('direct','inverse')]
    total=sum(x['T'] for x in test)
    assert total==12480
    prior=rec8('handoff_budget')['VERIFIED']['mixed_gate_sections']['remask']
    sub=prior['total_T']-prior['projection_T']+total
    assert sub==120024
    finish9('packed',dict(rows=len(z),projection_T=total,signs=sum(x['sign_lane_pairs'] for x in test),
        local_peak_Q=max(x['peak_Q'] for x in test),sites=rows,stress=stress,hashes=hashes,
        short_visits=sum(x['direct']['short'] for x in rows.values()),jumps=dict(stats),
        scope='Actual projection gates; reversible word charts. Physical row ports checked by SHA at both ends. Terminal on words.'),
        dict(named_gate_subtotal_T=sub,replaced_projection_T=prior['projection_T'],
             unpriced_chart_calls=4*13,unpriced_exit_calls=2,
             strict_missing_at_285_T=285e9/R0/889**2-COST-sub,full_T=None,new_score=None,
             full_Q=None,net_saving=None,build=False))
if __name__=='__main__':main()
