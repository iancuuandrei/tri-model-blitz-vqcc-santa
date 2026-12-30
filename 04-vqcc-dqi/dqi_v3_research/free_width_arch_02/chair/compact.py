# SPDX-License-Identifier: Apache-2.0
"""In the consumed prefix of E keep only u and v[1:], not the full parent.
These are boundary dimensions. The arithmetic scratch and selection are classical."""
from base import *
def denominator(d,q,u,v):
    a=prod(d,v)
    if len(q) and len(u):a[2:]^=prod(q,u)
    return a
def next_pair(d,q,u,v,e,stats,known=0):
    # e denotes the exact remaining high slots, starting at index 2t.
    t=len(u);rem=len(e)//2;n=e.shape[1];stop=np.ones(n,bool)
    a=denominator(d,q,u,v)
    if t:
        # coeff(u/A) from u*A and the inverse of A(z)^2 in the variable z^2.
        # This is not a low-space gate algorithm. Account for the temporaries separately.
        numer=cut(prod(u,a),2*(t+rem))
        H=series(np.ones_like(a[:1]),sq(a),t+rem)
        qv=front.flip(v[::-1],u[::-1])[::-1]
        pv=series(prod(qv,u),v,t-1) if t>1 else u[:0]
    def tap(k,ids):
        if k<known:return np.zeros(len(ids),np.int32)
        stats['predictions']+=len(ids)
        if not t:return np.zeros(len(ids),np.int32)
        j=2*t+k
        return np.bitwise_xor.reduce(mul(numer[j::-2,ids],H[:j//2+1,ids]),axis=0)
    for h in range(1,rem+1):
        ids=np.flatnonzero(stop)
        if not len(ids):break
        diff=e[h-1,ids]^tap(h-1,ids)
        chosen=diff!=0
        if not chosen.any():continue
        ix=ids[chosen];stop[ix]=False
        rho=diff[chosen]
        discrep=np.vstack([rho]+[e[k,ix]^tap(k,ix) for k in range(h,2*h)])
        # alpha = rho*d/(A^2 * discrep) mod z^(h+1), h may exceed t or m.
        z=mul(prod(lift(sq(a[:,ix])),discrep)[:h+1],I[rho])
        alpha=series(d[:,ix],z,h+1)
        if not t:
            U=np.vstack([blank(h-1,len(ix)),rho])
            V=alpha
        else:
            U=prod(alpha,u[:,ix]);V=prod(alpha,v[:,ix])
            if t>1:U[h+1:]^=mul(pv[:,ix],rho)
            V[h+1:]^=mul(qv[:,ix],rho)
        assert len(U)==t+h and len(V)==t+h+1 and (V[0]==1).all()
        stats['transitions']+=len(ix)
        stats['max_gap']=max(stats['max_gap'],h)
        yield ix,h,U,V
    ix=np.flatnonzero(stop)
    if len(ix):
        # The remaining E words are not generally zero. Cancel their predicted
        # values. A classical comparison enforces the valid-tail promise.
        for k in range(rem,len(e)):eq(e[k,ix],tap(k,ix))
        stats['terminal_prediction_nonzero']+=pop(e[:,ix].any(axis=0))
        yield ix,0,None,None
def solve(d,q,e,stats,initial=None,start_size=2):
    # At t the layout is D[1..m], Q, u[0:t], v[1:t+1], e[2t:].
    r=len(e)//2
    state=e.copy();degree_t=np.zeros(e.shape[1],np.int32)
    if initial is not None:
        degree_t=initial.copy()
        assert np.all((degree_t>=0)&(degree_t<=start_size))
    for t in range(r):
        active=np.flatnonzero(degree_t==t)
        if not len(active):continue
        u=state[:t,active]
        v=np.vstack((np.ones((1,len(active)),np.int32),state[t:2*t,active]))
        tail=state[2*t:,active]
        known=0
        if initial is not None:
            if t==1:known=2
            if start_size==4 and t==2:known=4
            if start_size==4 and t==3:known=2
            if known and not np.any(initial[active]==t):known=0
            if known and not np.all(initial[active]==t):
                # Newly reached t and the partial prefix can coexist. Only
                # the latter has precomputed discrepancies, so split the mask.
                raise ValueError('group packets by their initial order')
        for ix,h,U,V in next_pair(d[:,active],q[:,active],u,v,tail,stats,known):
            sub=active[ix];k=t+h
            if h:
                state[:2*k,sub]=np.vstack([U,V[1:]])
                degree_t[sub]=k
            else:
                state[2*t:,sub]=0
    # Publicly specified word layout for the returned child, after degree-dependent
    # permutation. This routing is not free on qubits.
    U=blank(r,len(degree_t));V=blank(r+1,len(degree_t));V[0]=1
    for t,ix in groups(degree_t):
        U[:t,ix]=state[:t,ix]
        V[1:1+t,ix]=state[t:2*t,ix]
    eq(np.maximum(degree(U)+1,degree(V)),degree_t)
    return U,V
def recover(d,q,u,v):
    # Direct inverse from the final padded pair, no pivot history or original E.
    a=denominator(d,q,u,v)
    return series(u,a,2*len(u))
def run(src):
    hx=hashlib.sha256();stats=collections.Counter();cuts=collections.Counter()
    for pos,s in pieces(src,1024):
        out=blank(70,s.shape[1])
        for ix,n,d,p1,q,e in packets(s):
            u,v=solve(d,q,e,stats)
            y=recover(d,q,u,v)
            eq(y,e)
            # Oracle-free cross-check against the inverse built in window.py via
            # the final digest. No F is constructed by this program, even for the check.
            out[:len(u),ix]=u;out[35:35+len(u),ix]=v[1:]
            cuts[len(q)]+=len(ix)
        hx.update(out.T.astype('<u2').tobytes())
        if pos==0:print('VERIFIED compact',len(src),dict(stats),flush=True)
    return dict(rows=len(src),child_padded_sha=hx.hexdigest(),counters=dict(stats),cuts=dict(cuts),
        boundary_words=70,frame_errors=0,child_pair_errors=0)
def main():
    x=source();old=read(ROUND/'receipts'/'window.json')['VERIFIED']
    trials=run(extras());regular=run(small(x))
    print('VERIFIED compact all',regular,trials,flush=True)
    if '--fast' in sys.argv:return
    for label,actual in [('local',regular),('designed',trials)]:
        expected=old[label];assert actual['child_padded_sha']==expected['child_padded_sha']
        assert actual['counters']['transitions']==sum(expected['right_jumps'].values())
    write('compact',dict(scope='Word-level E prefix substitution by u,v[1:]. Scratch for predictor, Bezout cofactor, routing and controls is NOT in the boundary size.',
        weighted=102400,historical=14,source_hash=sha(x),local=regular,designed=trials),
        dict(peak_Q=None,charged_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
