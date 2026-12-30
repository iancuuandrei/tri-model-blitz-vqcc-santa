# SPDX-License-Identifier: Apache-2.0
"""A nonlinear, lossless intermediate representation for a grouped tail update.
No F, no matrix pivot and no gcd assumption. The arithmetic scratch, in
particular decoded arrays in this CPU proof, is NOT a quantum width claim."""
from base import *
from sweep import join,unpack,degree_code,push,pop_step
from window import affine
PLAN=(23,27,30,32,34,35)
def group_head(d,q,e):
    # e is only the short prefix for the given threshold, including any
    # positions which are not consumed because of an incomplete last step.
    m=len(q); b=m+len(e)//2
    state=np.empty((2*b,e.shape[1]),np.int32)
    def enter(index,d,q,e):
        h=len(q)
        state[:2*h:2,index]=d[1:];state[1:2*h:2,index]=q;state[2*h:,index]=e
    enter(slice(None),d,q,e)
    level=np.full(e.shape[1],m,np.int32)
    for j in range(m,b):
        sel=np.flatnonzero(level==j)
        if not len(sel):continue
        D,Q,E=unpack(state[:,sel],j)
        for k,it in groups(first(E[:b-j])):
            if k<b-j:
                a,r,x=push(D[:,it],Q[:,it],E[:,it],k+1)
                enter(sel[it],a,r,x);level[sel[it]]=j+k+1
    return state,level
def encode(d,q,H,A,s,t):
    # Known block size t. The prefix H=E[:2t] retains all of its words.
    m=len(q);p=t-s-1;K=2*t-s
    assert 0<=2*p<=m and not H[:s].any() and H[s].all()
    U=prod(A[:p+1],H[s:t])[:p+1]
    eq(U[0],H[s])
    assert not prod(A,H)[t:2*t].any()
    # First p of Q, last p of U, then m-2p already useful coefficients of A.
    wire=np.vstack((q[:p],U[1:],A[K:m+s+2]))
    assert len(wire)==m
    return wire
def decode(d,wire,H,s,t):
    # Only the compressed state and branch dimensions enter this function.
    m=len(wire);p=t-s-1;K=2*t-s
    assert (K,m+s+2-K)==(t+p+1,m-2*p)
    U=np.vstack((H[s:s+1],wire[p:2*p]))
    scale=I[H[s]]
    lo=series(mul(U,scale),mul(H[s:],scale),K)
    num=lo[:t+1].copy()
    if p:num[s+2:]^=prod(wire[:p],U)[:p]
    v=series(num,d,t+1)
    dv=prod(d,v)
    cap=m+s+2
    partial=np.vstack((lo,wire[2*p:]))
    rhs=partial^dv[:cap]
    assert not rhs[:s+2].any()
    q=series(mul(rhs[s+2:],scale),mul(U,scale),m) if m else wire
    eq(q[:p],wire[:p])
    if p:
        full=np.vstack((partial,dv[cap:]^prod(q,U)[m:]))
    else:full=partial
    return q,full
def transport(d,wire,H,T,s,t,back):
    # H never changes. T first goes through the linear part with the
    # appropriate offset. q and a here are *decoded*, not external registers.
    q,a=decode(d,wire,H,s,t)
    if not len(T):return q,a,T
    mix=cut(prod(a,H)[2*t:],len(T))
    if back:
        out=series(prod(d,T)[:len(T)]^mix,a,len(T))
    else:
        out=series(prod(a,T)[:len(T)]^mix,d,len(T))
    return q,a,out
def submit(d,q,e,A,s,t,back,stats,watch=None):
    m=len(q);p=t-s-1
    assert len(A)==m+t+1 and len(e)==70-2*m
    H=e[:2*t];T=e[2*t:]
    if 2*p>m:
        # Split off one jump. This is decided solely by m, t and ord H.
        # It is necessary only for short original prefixes.
        assert m<8 and p>0
        h=s+1
        a,b,v=push(d,q,H,h)
        assert len(b)>=19 and len(v)==2*(t-h)
        if not back:stats['split']+=e.shape[1]
        if not back:
            sub=submit(d,q,e,a,s,h,back,stats)
            T=sub[2*(t-h):]
            eq(sub[:2*(t-h)],v)
        rest=np.vstack((v,T));s2=first(v)
        tail=blank(len(T),e.shape[1])
        for j,i in groups(s2):
            assert j<t-h
            tail[:,i]=submit(a[:,i],b[:,i],rest[:,i],A[:,i],j,t-h,back,stats)
        if back:
            # The first update's inverse processes the additional short
            # prefix v as well as the long suffix. It was never read as H.
            y=submit(d,q,np.vstack((H[:2*h],v,tail)),a,s,h,True,stats)
            eq(y[:2*(t-h)],H[2*h:])
            return y[2*(t-h):]
        return tail
    wire=encode(d,q,H,A,s,t)
    assert len(d)-1+len(wire)+len(H)+len(T)==70
    if watch is not None and m==18 and t==5 and s==0 and watch['n']<2048:
        n=min(2048-watch['n'],e.shape[1])
        watch['x'].append(np.vstack((d[1:,:n],wire[:,:n],e[:,:n])).T.astype('<u2'))
        watch['n']+=n
    got,a,out=transport(d,wire,H,T,s,t,back)
    eq(got,q);eq(a,A)
    assert (a[0]==1).all()
    if not back:
        stats['order_'+str(p)]+=e.shape[1]
        stats['q0_zero']+=pop(q[0]==0) if m else 0
        stats['D_top_zero']+=pop(d[-1]==0)
        stats['A_top_zero']+=pop(A[-1]==0)
        stats['delay_nonzero']+=e.shape[1] if s else 0
    return out
def advance(z,levels,limit,stats,watch):
    for m,sub in groups(levels.copy()):
        ids=np.arange(len(levels))[sub];assert m<=limit
        d,q,e=unpack(z[:,sub],m)
        state,level=group_head(d,q,e[:2*(limit-m)])
        for k,sub2 in groups(level):
            if k==m:continue
            t=k-m
            xs=np.arange(len(ids))[sub2]
            for s,i in groups(first(e[:t,xs])):
                J=xs[i];IX=ids[J]
                a,b,res=unpack(state[:,J],k)
                y=submit(d[:,J],q[:,J],e[:,J],a,s,t,False,stats,watch)
                eq(res,y[:len(res)])
                z[:,IX]=join(a,b,y);levels[IX]=k
def oldhead(a,b,threshold):
    # Peel just enough normalized adjacent rows. Neither H nor a copy of
    # the previous frame enters this function. The high tail is untouched.
    k=len(b);n=a.shape[1]
    q=[(np.arange(n),a,b,blank(0,n))]
    while q:
        ix,A,B,V=q.pop()
        if len(B)<=threshold:
            yield ix,A,B,V
        else:
            for s,sel in groups(first(B)):
                q.append((ix[sel],*pop_step(A[:,sel],B[:,sel],V[:,sel],s+1)))
def retreat(z,levels,threshold,stats):
    for k,i in groups(levels.copy()):
        if k<=threshold:continue
        ids=np.arange(len(levels))[i]
        a,b,T=unpack(z[:,i],k)
        for ix,d,q,H in oldhead(a,b,threshold):
            m=len(q);t=k-m
            for s,j in groups(first(H[:t])):
                J=ix[j];IX=ids[J]
                head=H[:,j]
                tail=submit(d[:,j],q[:,j],np.vstack((head,T[:,J])),a[:,J],s,t,True,stats)
                z[:,IX]=join(d[:,j],q[:,j],np.vstack((head,tail)))
                levels[IX]=m
def run(src,watch=None):
    h=hashlib.sha256();f=hashlib.sha256()
    stats=collections.Counter()
    for pos,s in pieces(src,4096):
        x=blank(70,s.shape[1]);m=np.full(s.shape[1],-1,np.int32)
        for j,_,d,_,q,e in packets(s):
            m[j]=len(q);x[:,j]=join(d,q,e)
        original=x.copy();level=m.copy()
        for b in PLAN:advance(x,m,b,stats,watch)
        eq(degree_code(x),m)
        f.update(original.T.astype('<u2').tobytes());h.update(x.T.astype('<u2').tobytes())
        live=degree_code(x)
        for b in reversed((18,)+PLAN[:-1]):retreat(x,live,b,stats)
        eq(x,original);eq(live,level)
        if not pos:print('VERIFIED nonlinear exchange',len(src),dict(stats),flush=True)
    return dict(rows=len(src),histogram=dict(stats),initial=f.hexdigest(),final=h.hexdigest(),
        frame_errors=0,decode_errors=0,tail_errors=0)
def main():
    src=source()
    watch={'n':0,'x':[]}
    geom=run(extras());test=run(small(src),watch)
    if '--fast' in sys.argv:return
    g=read(ROUND/'receipts'/'blocks.json')['VERIFIED']
    assert list(PLAN)==g['schedule']
    for k,v in [('designed',geom),('local',test)]:
        assert v['initial']==g[k]['frame_hash'] and v['final']==g[k]['terminal_hash']
    mat=np.vstack(watch['x'])
    rank=affine(mat)
    assert mat.shape==(2048,70) and rank==840
    print('VERIFIED nonlinear chart',test,geom,rank,flush=True)
    write('exchange',dict(scope='Both senses, six successive block thresholds. State after the nonlinear exchange has 70 words conditional on branch dimensions. Decoder temporaries and routing are not quantum resources.',
        source_hash=sha(src),weighted=102400,historical=14,local=test,designed=geom,
        first_cut=dict(rows=2048,sha256=sha(mat),bits=840,rank=rank),schedule=PLAN),
        dict(quantum_width=None,full_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
