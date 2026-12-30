# SPDX-License-Identifier: Apache-2.0
"""Predicted series coordinates X=e/d. A complete word-level traversal.
At a join only the two current rows, the original tail and endpoint degree
are used. The auxiliary pair F,V is temporary and is not assumed free."""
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
def join5(z,lev,lo,k,b,back,stats):
    n=2*(b-k)
    for m,sel in groups(lev):
        if m<=lo:continue
        ix=np.arange(len(lev))[sel]
        A,B,_=ag.decode(z[:2*k+1,sel],m)
        for sub,D,Q,F,V in undo_rows(A,B,lo):
            J=ix[sub];i=len(Q);a=A[:,sub];t=m-i
            assert len(V)==t
            if not back:
                c=prod(F,D)
                if len(Q):c[2:]^=prod(V,Q)
                eq(c,a)
            start=2*(k-i)
            # offset is a slice of V/(D A), not of a recovered input e.
            offset=ag.solve(cut(V,start+n),prod(D,a),start+n)[start:]
            z[2*k+1:2*b+1,J]^=offset
            if not back:
                stats['actions']+=len(J);stats['nonzero_offset']+=pop(offset.any(axis=0))
                stats['unconsumed_left']+=len(J) if m<k else 0
                stats['early_left_cut']+=len(J) if i<lo else 0
                stats['peeled_degree']+=t*len(J)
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
            x=ag.solve(e,d,len(e))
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
            w[:,sel]=ag.encode(d,q,prod(d,x)[:len(x)])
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
    done5('xwalk',dict(cohorts=tests,scope='New full word-level action from live rows, gaps included. Backward traversal starts at the final coordinate packet.'),
       dict(missing=['entry conversion to X','costs and maximum live workspace for offsets','branch selectors','output interface'],complete_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
