# SPDX-License-Identifier: Apache-2.0
"""One normalized denominator, adjacent cofactor and one residual.
Walk the degree cuts in both directions. No F, C, or list of quotients
is created by either direction. CPU slicing is not a coherent selector."""
from base import *
def unpack(z,m):
    return np.vstack((np.ones_like(z[:1]),z[:2*m:2])),z[1:2*m:2],z[2*m:]
def join(d,q,e):
    assert len(d)==len(q)+1 and 2*len(q)+len(e)==70 and (d[0]==1).all()
    z=np.empty((70,d.shape[1]),np.int32)
    z[:2*len(q):2]=d[1:];z[1:2*len(q):2]=q;z[2*len(q):]=e
    return z
def reciprocal(x,k):
    assert x[0].all()
    y=mul(x[:k],I[x[0]])
    a=blank(k,x.shape[1]);a[0]=1
    return series(a,y,k)
def push(d,q,e,h):
    m=len(q);r=len(e)//2
    assert 1<=h<=r and not e[:h-1].any()
    u=e[h-1:];rho=u[0]
    # W = rho/U (mod z^(h+1)), then alpha=W/D mod z^(h+1).
    w=reciprocal(u,h+1)
    alpha=series(w,d,h+1)
    a=prod(d,alpha)
    if m:a[h+1:]^=mul(rho,q)
    eq(a[:h+1],w)
    b=np.vstack((blank(h-1,d.shape[1]),mul(d,I[rho])))
    newlen=2*(r-h)
    v=prod(a,u)[:newlen+h+1]
    eq(v[0],rho);assert not v[1:h+1].any()
    tail=series(v[h+1:],d,newlen) if newlen else v[:0]
    return a,b,tail
def pop_step(a,b,tail,h):
    assert h>0 and not b[:h-1].any() and b[h-1].all()
    rho=I[b[h-1]]
    d=mul(b[h-1:],rho)
    alpha=series(a[:h+1],d,h+1)
    num=a^prod(d,alpha)
    assert not num[:h+1].any()
    q=mul(num[h+1:],I[rho])
    w=blank(h+1+len(tail),a.shape[1]);w[0]=rho
    if len(tail):w[h+1:]=prod(d,tail)[:len(tail)]
    u=series(w,a,len(w))
    e=np.vstack((blank(h-1,a.shape[1]),u))
    return d,q,e
def degree_code(z):
    # Last nonzero pair, no external degree. A final residual is entirely zero.
    return np.max(np.where((z[::2]|z[1::2])!=0,np.arange(1,36)[:,None],0),axis=0)
def sweep(z,levels,stop_at_cut=False):
    # Only for CPU batching. At the circuit boundary the labels must be obtained
    # coherently or transported in the physical layout and subsequently erased.
    live=levels.copy();stopped=np.zeros(len(levels),bool)
    result=z.copy()
    jumps=collections.Counter()
    for m in range(36):
        ids=np.flatnonzero((live==m)&~stopped)
        if not len(ids):continue
        d,q,e=unpack(result[:,ids],m)
        for k,sub in groups(first(e)):
            idx=ids[sub]
            if k==len(e) or (stop_at_cut and m+k+1>18):
                stopped[idx]=True;continue
            h=k+1
            assert m+h<=35
            a,b,t=push(d[:,sub],q[:,sub],e[:,sub],h)
            result[:,idx]=join(a,b,t);live[idx]=m+h
            jumps[h]+=len(idx)
    assert stopped.all()
    return result,live,jumps
def reverse(z,stop=0):
    y=z.copy();levels=degree_code(z);jumps=collections.Counter()
    for m in range(35,stop,-1):
        ids=np.flatnonzero(levels==m)
        if not len(ids):continue
        a,b,e=unpack(y[:,ids],m)
        for k,sub in groups(first(b)):
            h=k+1;assert h<=m
            t=ids[sub]
            y[:,t]=join(*pop_step(a[:,sub],b[:,sub],e[:,sub],h))
            jumps[h]+=len(t)
            levels[t]=m-h
    return y,levels,jumps
def verify_one(s):
    # At the outer boundary use the original prefix calculation for comparison.
    # No right moment sequence is used, not even by the S-to-(D,N) test oracle.
    inp=np.empty_like(s);labels=np.full(s.shape[1],-1,np.int32)
    for ids,n,d,p1,q,e in packets(s):
        inp[:,ids]=join(d,q,e)
        labels[ids]=len(q)
    assert (labels>=0).all()
    z,deg,j=sweep(inp,labels)
    eq(degree_code(z),deg)
    # Verify normalized (D,N) and (D,Q) independently against the whole problem.
    mn=blank(70,len(deg))
    for ids,n,d,p1,q in convergents(s,35):
        k=len(q);assert (deg[ids]==k).all()
        eq(z[:,ids],join(d,q,blank(70-2*k,len(ids))))
        if k:
            rebuilt=front.flip(d[::-1],q[::-1])[::-1]
            eq(rebuilt,n)
            mn[:k,ids]=rebuilt;mn[35:35+k,ids]=d[1:]
        else:assert not s[:,ids].any()
    part,back,ju=reverse(z,18)
    eq(part,inp);eq(back,labels);assert ju==j
    # Recover the original moments from the right output alone. Continue the
    # descending sweep from the cut rather than storing or replaying forward data.
    restored=part.copy();prefix=collections.Counter()
    for m in range(18,0,-1):
        ids=np.flatnonzero(back==m)
        if not len(ids):continue
        a,b,e=unpack(restored[:,ids],m)
        for k,sub in groups(first(b)):
            h=k+1;assert h<=m
            ix=ids[sub]
            restored[:,ix]=join(*pop_step(a[:,sub],b[:,sub],e[:,sub],h))
            back[ix]=m-h;prefix[h]+=len(ix)
    eq(restored,s);assert not back.any()
    return inp,z,mn,labels,deg,j,prefix
def run(a):
    hh=[hashlib.sha256() for _ in range(3)]
    hist=[collections.Counter() for _ in range(4)]
    for pos,s in pieces(a):
        u,z,mn,m,k,j,left=verify_one(s)
        for h,x in zip(hh,(u,z,mn)):h.update(x.T.astype('<u2').tobytes())
        for h,x in zip(hist,(map(int,m),map(int,k),j,left)):h.update(x)
        if not pos:print('VERIFIED one-residue sweep',len(a),s.shape[1],j,flush=True)
    return dict(rows=len(a),frame_sha=hh[0].hexdigest(),final_DQ_sha=hh[1].hexdigest(),padded_ND_sha=hh[2].hexdigest(),
                cuts=dict(hist[0]),degrees=dict(hist[1]),right_jumps=dict(hist[2]),prefix_jumps=dict(hist[3]),
                output_errors=0,reverse_cut_errors=0,restored_moment_errors=0)
def main():
    src=source()
    x=run(extras());r=run(small(src))
    print('VERIFIED',r,flush=True)
    if '--fast' in sys.argv:return
    assert r['padded_ND_sha']==read(OLD/'receipts'/'lifting.json')['VERIFIED']['merged_sha256']
    assert r['cuts']=={18:102376,17:38} and len(x['cuts'])==19
    write('sweep',dict(scope='Word-level right residual to whole parent D,Q. Inverse reconstructs the cut and all original moments. No coherent width or gate claim.',
        weighted=102400,historical=14,source_hash=sha(src),local=r,designed=x,F_coefficients=0,quotient_history_words=0),
        dict(peak_Q=None,charged_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
