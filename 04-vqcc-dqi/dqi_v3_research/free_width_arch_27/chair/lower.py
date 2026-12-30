# SPDX-License-Identifier: Apache-2.0
"""At degree 18 the lower W calculation fits entirely inside the independent
halves of f and g. Every input comes from a real weighted moment row.
Compare a schoolbook triangular implementation and public interpolation.
"""
from normalized_product import *
from first import net,g
from chart import vdm,powrow,hold,axpy,pack,equal as same
from functools import cache
def terms(l,c,h,d):
    src=tuple(range(l,min(c,(h-2)//d+1)))
    dst=tuple(range(max(c,d*l+1),h))
    return src,dst
@cache
def plan(l,h,d,school):
    if h-l<=1:return (0,0,'-')
    candidates=[]
    for c in range(l+1,h):
        u,v=terms(l,c,h,d)
        vcost=(len(u)-1)*d+len(v) if u and v else 0
        count=sum(j>i*d for i in u for j in v)
        use=school or count<=vcost
        cost=(count if use else vcost)+plan(l,c,d,school)[0]+plan(c,h,d,school)[0]
        candidates.append((cost,c,'scalar' if use else 'middle'))
    return min(candidates)
def combine(s,regs,sig):
    a,d0=hold(s,[w[0] for w in regs],sig)
    b,d1=hold(s,[w[1] for w in regs],sig)
    def undo():d1();d0()
    return a+b,undo
def transfer(s,a,x,l,h,d,school,undo=False):
    price,c,mode=plan(l,h,d,school)
    if not price:return
    charge=s.t_count()
    lo=(l,c);hi=(c,h)
    if (d==1)^undo:lo,hi=hi,lo
    transfer(s,a,x,*lo,d,school,undo)
    src,dst=terms(l,c,h,d)
    tensor=B.tensor24() if d==1 else net(False)
    if mode=='scalar':
        for i in src:
            for j0 in dst:
                j1=j0-1-d*i
                if j1>=0:s.emit_bipartite(B.both(a[j1]),B.both(x[i]),B.both(x[j0]),tensor)
    elif src and dst:
        width=(len(src)-1)*d+len(dst)
        ix=dst[0]-1-d*src[-1]
        assert ix+width<=len(a)
        for t,line in enumerate(vdm(width)):
            coeff=a[max(ix,0):ix+width];wt=line[max(-ix,0):]
            assert any(wt)
            v,clear=combine(s,coeff,wt)
            w,restore=combine(s,[x[i] for i in src],powrow(t,len(src))[::-1])
            def fan():
                for j0,val in zip(dst[1:],powrow(t,len(dst))[1:],strict=True):
                    for z in range(2):axpy(s,x[dst[0]][z],x[j0][z],val)
            fan();s.emit_bipartite(v,w,B.both(x[dst[0]]),tensor);fan()
            restore();clear()
    transfer(s,a,x,*hi,d,school,undo)
    assert s.t_count()-charge==99*price
def fixture(q):
    source=j.data6()[j.COHORTS['weighted']]
    if q:source=source[::79]
    n=len(source);src=np.empty((n,71),np.uint16);dst=np.empty_like(src)
    # Independent reference evolves both rows U,V. Its arithmetic is not charged
    # to the isolated lower-window stage and provides no additional controls.
    for i in range(0,n,2048):
        raw=source[i:i+2048,69::-1].T.astype(Z);m=len(raw[0])
        U=C.linear(C.inputs()[0],raw).reshape(35,2,m)
        V=zero(*U.shape);V[0]=one(m)
        F=one(m)[None];G=zero(0,2,m)
        for r in range(18):
            d=inv(times(F[0],U[0]));dd=np.stack((d,rev(d)))
            fn=add_mul(F,dd,G,0)
            u=V^times(d,U)
            assert not u[0].any()
            U,V=u[1:]^times(rev(d),U[:-1]),U[:-1]
            F,G=fn,F
        assert len(F)==19 and len(G)==18 and U[0].any(0).all()
        a=F[0].copy()
        f=times(inv(a),F);qg=times(a,G)
        z=encode(a,f,qg)
        y=C.prod(U,V)[:17]
        w=times(inv(a),U[:9])
        eq(y[0],w[0])
        aa,ff,gg=decode(z);eq(aa,a);eq(ff,f);eq(gg,qg)
        expected=y.copy()
        expected[:9]=w
        assert len(z)==37
        src[i:i+m]=np.vstack((z,y.reshape(34,m))).T
        dst[i:i+m]=np.vstack((z,expected.reshape(34,m))).T
        # Verify the program with the actual expected prefix of W in hand.
        calc=y[:9].copy();unit_product(calc,f,False);frobenius(calc,qg,1,1,True);eq(calc,w)
    return src,dst
def exercise(src,dst,school):
    n=len(src);w=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(src.T),n,0,852);before=s.v.copy()
    # a, f[1:9], g[0:9], middle scalar, y[0:17]. All pairs refer to live bits.
    f=[w[i:i+2] for i in range(2,18,2)]
    g0=[w[i:i+2] for i in range(18,36,2)]
    y=[w[i:i+2] for i in range(37,71,2)]
    transfer(s,f,y,0,9,1,school)
    first_cost=s.t_count()
    transfer(s,g0,y,0,9,2,school)
    same(s,w,dst.T);price=s.t_count()
    phase=B.ag.phase_probe(s,852)
    transfer(s,g0,y,0,9,2,school,True)
    transfer(s,f,y,0,9,1,school,True)
    assert s.phase==phase and s.v==before and not s.next_mid
    s.check_clean()
    assert s.t_count()==2*price and s.peak==852
    return dict(rows=n,peak_Q=s.peak,forward_T=price,return_T=price,total_T=2*price,
        unit_T=first_cost,frobenius_T=price-first_cost,HMR=s.next_mid,failed_values=0,failed_phases=0,
        unclean_scratch=0,ops=dict(s.ops))
def main():
    q='--fast' in sys.argv
    src,dst=fixture(q)
    print('VERIFIED fixture',len(src),flush=True)
    opt=exercise(src,dst,False);old=exercise(src,dst,True)
    for k in ('forward_T','unit_T','frobenius_T'):assert opt[k]<old[k]
    print('VERIFIED',opt,old,flush=True)
    finish('lower',dict(interpolated=opt,schoolbook=old,saved=old['total_T']-opt['total_T'],
        input_sha=hashlib.sha256(src.tobytes()).hexdigest(),output_sha=hashlib.sha256(dst.tobytes()).hexdigest()),
        scope='Isolated normalized t-basis lower W computation at i=18. Neither implementation prepares the input prefix, changes the quotient or updates the higher half.')
if __name__=='__main__':main()
