# SPDX-License-Identifier: Apache-2.0
"""Diagonal coordinate H=e(1+z²qe)/d. The join uses a correction from the
continuant only. No raw e, H or old denominator read at a long boundary."""
from local5 import *
from shape import PLAN
def inv_series(d,n):
    if n==0:return d[:0]
    one=blank(n,d.shape[1]);one[0]=1
    return ag.solve(one,d,n)
def forward(d,q,x,h):
    assert h>=1 and not x[:h-1].any() and x[h-1].all() and len(x)>=2*h
    w=x[h-1:2*h]
    # d^2 has only even terms.
    p=w.copy();p[0]=mul(sq(d[0]),w[0]);p[1]=mul(sq(d[0]),w[1])
    for j in range(2,h+1):
        m=min(len(d),1+j//2)
        p[j]=np.bitwise_xor.reduce(mul(sq(d[:m]),w[j::-2][:m]),axis=0)
    f=inv_series(p,h+1)
    a=prod(f,d)
    if len(q):a[h+1:]^=q
    b=sh(d,h-1)
    return a,b
def peel_one(a,b,h):
    d=b[h-1:]
    f=ag.solve(a,d,h+1)
    p=a^prod(f,d);assert not p[:h+1].any()
    return d,p[h+1:],f
def undo_rows(a,b,base):
    # A_final = F a + z^2 V b before each descent.
    u=np.ones((1,a.shape[1]),np.int32)
    v=blank(0,a.shape[1])
    todo=[(np.arange(a.shape[1]),a,b,u,v)]
    while todo:
        ix,d,q,u,v=todo.pop()
        if len(q)<=base:
            yield ix,d,q,u,v
        else:
            for j,sub in groups(first(q)):
                h=j+1;assert h<=len(q)
                dn,qn,f=peel_one(d[:,sub],q[:,sub],h)
                un=prod(u[:,sub],f)
                if len(v):un[h+1:]^=v[:,sub]
                vn=sh(u[:,sub],h-1)
                todo.append((ix[sub],dn,qn,un,vn))
def encodeH(d,q,e):
    y=e.copy()
    if len(q) and len(e)>2:
        y[2:]^=prod(q,polysq(e))[:len(e)-2]
    return ag.solve(y,d,len(e))
def decodeH(d,q,H):
    # e = d H + z² q e². Strictly triangular, even for an early zero.
    y=prod(d,H)[:len(H)]
    if len(q):
        for j in range((len(H)-1)//2):
            start=2*j+2;m=min(len(q),len(H)-start)
            y[start:start+m]^=mul(q[:m],sq(y[j]))
    return y
def polysq(x):
    out=blank(2*len(x),x.shape[1])
    out[::2]=sq(x)
    return out
def join5(z,lev,lo,k,b,back,stats):
    n=2*(b-k)
    assert n in (2,4,6)
    for m,sel in groups(lev):
        if m<=lo:continue
        ix=np.arange(len(lev))[sel]
        A,B,R=ag.decode(z[:2*k+1,sel],m)
        s=2*(k-m)
        assert len(R)==s and not R[:s//2].any()
        for sub,D,Q,F,V in undo_rows(A,B,lo):
            J=ix[sub];i=len(Q);a=A[:,sub];t=m-i
            start=2*(k-i)
            assert start==2*t+s
            # K=[FV/A²] at the ABSOLUTE boundary, also when a gap
            # straddles the cut. F and V are the top entries of the
            # transfer matrix found by reversing the current polynomial pair.
            offset=ag.solve(cut(prod(F,V),start+n),polysq(a),start+n)[start:]
            T=z[2*k+1:2*b+1,J].copy()
            if not back:T^=offset
            if n==4:
                lead=R[s//2,sub] if s else T[0]
                T[2:]^=mul(prod(a[:2],B[:2,sub])[:2],sq(lead))
            if n==6:
                assert not s and lo==18 and k==19
                W=prod(prod(a[:4],B[:4,sub])[:4],polysq(T[:2]))[:4]
                if t==1:W[2:]^=mul(prod(D[:2],Q[:2])[:2],sq(T[0]))
                T[2:]^=W
            if back:T^=offset
            z[2*k+1:2*b+1,J]=T
            if not back:
                stats['actions']+=len(J);stats['nonzero_offset']+=pop(offset.any(axis=0))
                stats['unconsumed_left']+=len(J) if m<k else 0
                stats['early_left_cut']+=len(J) if i<lo else 0
                stats['peeled_degree']+=t*len(J)
                if k-lo>=4:
                    stats['long']+=len(J)
                    stats['long_incomplete']+=len(J) if s else 0
                    stats['long_nonzero_lead']+=pop(R[s//2,sub]!=0) if s else 0
                    stats['long_n4']+=len(J) if n==4 else 0
def leaf5(z,lev,b,back,stats):
    if back:
        ids=np.flatnonzero(lev==b)
        if not len(ids):return
        a,q,_=ag.decode(z[:2*b+1,ids],b)
        for j,sel in groups(first(q)):
            h=j+1;assert h<=b
            ix=ids[sel]
            d,u,f=peel_one(a[:,sel],q[:,sel],h)
            x=sh(inv_series(prod(d,a[:,sel]),h+1),h-1)
            z[:2*b+1,ix]=ag.encode(d,u,x);lev[ix]=b-h
    else:
        for i,sel in groups(lev.copy()):
            ix=np.arange(len(lev))[sel]
            d,q,x=ag.decode(z[:2*b+1,ix],i)
            h=b-i;assert h>=1
            sub=np.flatnonzero(first(x[:h])==h-1)
            if not len(sub):continue
            u,v=forward(d[:,sub],q[:,sub],x[:,sub],h)
            z[:2*b+1,ix[sub]]=ag.encode(u,v,u[:0]);lev[ix[sub]]=b
            stats['jump_'+str(h)]+=len(sub)
def visit(z,lev,i,b,back,stats):
    if i+1==b:return leaf5(z,lev,b,back,stats)
    k=PLAN[i,b]
    if back:visit(z,lev,k,b,True,stats)
    else:visit(z,lev,i,k,False,stats)
    join5(z,lev,i,k,b,back,stats)
    if back:visit(z,lev,i,k,True,stats)
    else:visit(z,lev,k,b,False,stats)
def run(src):
    hist=collections.Counter();hs=Hs('frame_sha','final_DQ_sha','retained_scale','gauge_normal')
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for ix,_,d,_,q,e in packets(s):
            x=encodeH(d,q,e)
            w[:,ix]=ag.encode(d,q,x);lev[ix]=len(q)
        before=w.copy();old=lev.copy()
        visit(w,lev,18,35,False,hist)
        final=ag.unscale(w)
        degree_out=degree_code(final[1:]);eq(degree_out,lev)
        w=ag.unscale(final,True)
        visit(w,degree_out,18,35,True,hist)
        eq(degree_out,old);eq(w,before)
        for m,sel in groups(old):
            d,q,x=ag.decode(w[:,sel],m)
            w[:,sel]=ag.encode(d,q,decodeH(d,q,x))
        for h,x in zip(hs.values(),(w[1:],final[1:],final[:1],final)):
            h.update(canonical_bytes(x))
        if not pos:print('VERIFIED first batch',len(src),dict(hist),flush=True)
    return dict(rows=len(src),stats=dict(hist),**hexes(hs),forward_errors=0,reverse_errors=0)
def main():
    src=source();old=rec4('shape')['VERIFIED']['cohorts'];tests={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',src[:102400])]:
        if '--fast' in sys.argv and name=='weighted':x=x[99000:102400]
        r=run(x)
        if '--fast' in sys.argv and name=='weighted':return
        for k in ('rows','frame_sha','final_DQ_sha','retained_scale','gauge_normal'):
            assert r[k]==old[name][k],(name,k)
        for k,p in [('actions','block_actions'),('unconsumed_left','nonempty_subtail'),('early_left_cut','old_degree_below_threshold'),('peeled_degree','peel_orders')]:
            assert r['stats'].get(k,0)==old[name]['stats'].get(p,0)
        tests[name]=r;print('VERIFIED',name,len(x),r['final_DQ_sha'],flush=True)
    done5('hwalk',dict(cohorts=tests,scope='H coordinates on the full tree. Early stop, crossing jumps and all different cuts included. Scalar operations only.'),
       dict(missing=['entry conversion to H','costs and maximum live workspace for offsets','branch selectors','output interface'],complete_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
