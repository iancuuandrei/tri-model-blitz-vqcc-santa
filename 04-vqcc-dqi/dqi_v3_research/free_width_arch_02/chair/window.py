# SPDX-License-Identifier: Apache-2.0
"""A two-coordinate discrepancy window on the original E. No materialized
quotient F, no transformed tail and no recursive lower problem. Word-level only."""
from base import *
from sweep import join,unpack,degree_code,reciprocal
def coordinate(A,E,k):
    lo=max(0,k+1-len(E));hi=min(len(A),k+1)
    assert 0<=lo<hi
    return np.bitwise_xor.reduce(mul(A[lo:hi],E[k-hi+1:k-lo+1][::-1]),axis=0)
def forward(d,q,e,capture=None):
    """E never changes. A and B are normalized at each new convergent."""
    m=len(q);r=len(e)//2
    ncols=e.shape[1];state=blank(70,ncols);jumps=collections.Counter()
    pending={0:[(np.arange(ncols),d,q)]};count=0
    for t in range(r+1):
        if t not in pending:continue
        queue=pending.pop(t)
        ids=np.concatenate([p[0] for p in queue]);A=np.hstack([p[1] for p in queue]);B=np.hstack([p[2] for p in queue])
        if capture is not None and m==18 and t in capture:
            buf=capture[t];n=min(2048-buf['count'],len(ids))
            if n>0:
                x=np.vstack((A[1:,:n],B[:,:n],e[:,ids[:n]],d[1:2,ids[:n]])).T.astype('<u2')
                buf['parts'].append(x);buf['count']+=n
        rest=np.arange(len(ids))
        # Search only the first r-t discrepancies. If all vanish, a proper
        # remaining rational function on a valid input must be zero.
        for h in range(1,r-t+1):
            if not len(rest):break
            live=ids[rest]
            first=coordinate(A[:,rest],e[:,live],2*t+h-1);count+=len(rest)
            ok=first!=0
            if ok.any():
                ix=rest[ok];sub=live[ok]
                a=A[:,ix];b=B[:,ix];rho=first[ok]
                w=e[:,sub]
                vals=np.vstack([rho]+[coordinate(a,w,k) for k in range(2*t+h,2*t+2*h)])
                count+=h*len(ix)
                # The h+1 coefficients of A*E at the first discrepancy
                # equal the initial D times the new residual header.
                top=series(vals,d[:,sub],h+1)
                alpha=series(reciprocal(top,h+1),a,h+1)
                anew=prod(a,alpha)
                if len(b):anew[h+1:]^=mul(rho,b)
                bnew=np.vstack((blank(h-1,len(sub)),mul(a,I[rho])))
                pending.setdefault(t+h,[]).append((sub,anew,bnew))
                jumps[h]+=len(sub)
            rest=rest[~ok]
        if len(rest):
            state[:,ids[rest]]=join(A[:,rest],B[:,rest],blank(2*(r-t),len(rest)))
    assert not pending
    return state,jumps,count
def unwind(z):
    """Undo just the suffix past the initial cut. Return both right polynomials
    and the original frame. This procedure only receives the final 70 words."""
    labels=degree_code(z)
    restored=np.full_like(z,-1);children=blank(70,z.shape[1])
    pending={}
    for k0,sel in groups(labels):
        ids=np.arange(len(labels))[sel];b=z[:,sel]
        a,q,_=unpack(b,k0)
        pending[k0]=[(ids,a,q,np.ones_like(a[:1]),a[:0])]
    for k in range(35,-1,-1):
        for ids,a,b,v,u in pending.pop(k,[]):
            if k<=18:
                r=35-k
                # The merged denominator is recomputed from d,q,v,u. No copy needed.
                scale=prod(a,v)
                if len(b) and len(u):scale[2:]^=prod(b,u)
                e=series(u,scale,2*r)
                restored[:,ids]=join(a,b,e)
                children[:len(u),ids]=u
                children[35:35+len(v)-1,ids]=v[1:]
                continue
            for n,sel in groups(first(b)):
                h=n+1;assert h<=k
                q=b[:,sel];A=a[:,sel];V=v[:,sel];U=u[:,sel]
                rho=I[q[n]]
                d=mul(q[n:],rho)
                alpha=series(A[:h+1],d,h+1)
                zz=A^prod(d,alpha);assert not zz[:h+1].any()
                old=mul(zz[h+1:],I[rho])
                w=prod(alpha,V)
                if len(U):w[h+1:]^=mul(U,q[n])
                t=np.vstack((blank(h-1,len(rho)),mul(V,rho)))
                pending.setdefault(k-h,[]).append((ids[sel],d,old,w,t))
    assert not pending and (restored>=0).all()
    return restored,children
def affine(x):
    base=int.from_bytes(x[0].tobytes(),'little')
    piv={}
    for row in x[1:]:
        a=base^int.from_bytes(row.tobytes(),'little')
        while a:
            i=a.bit_length()
            if i not in piv:piv[i]=a;break
            a^=piv[i]
        if len(piv)==12*x.shape[1]:break
    return len(piv)
def ranks(capture):
    out=[]
    for t,v in capture.items():
        z=np.vstack(v['parts']);assert len(z)==2048
        k=18+t
        l=min(k,2*t+1)
        slim=np.hstack((z[:,:l],z[:,k:k+l],z[:,2*k:-1]))
        out.append(dict(step=t,rows=len(z),sha256=sha(z),triple_word_bits=12*(2*k+34),
          triple_rank=affine(z[:,:-1]),plus_D1_rank=affine(z),truncated_current_rank=affine(slim)))
    return out
def run(a,capture=None):
    out=[hashlib.sha256() for _ in range(3)];count=0;jumps=collections.Counter()
    for pos,s in pieces(a):
        state=blank(70,s.shape[1]);entry=np.empty_like(state);ref=blank(70,s.shape[1])
        for ids,n,d,p1,q,e in packets(s):
            z,steps,terms=forward(d,q,e,capture)
            entry[:,ids]=join(d,q,e)
            state[:,ids]=z;count+=terms;jumps.update(steps)
            # Oracle invocation is outside both algorithms. It is never given to forward or unwind.
            u,v=right_reference(d,q,e)
            ref[:len(u),ids]=u;ref[35:35+len(v)-1,ids]=v[1:]
        start,pair=unwind(state)
        eq(start,entry);eq(pair,ref)
        for h,x in zip(out,(entry,state,pair)):h.update(x.T.astype('<u2').tobytes())
        if pos==0:print('VERIFIED discrepancy windows',len(a),s.shape[1],jumps,flush=True)
    return dict(rows=len(a),frame_sha=out[0].hexdigest(),final_DQ_sha=out[1].hexdigest(),child_padded_sha=out[2].hexdigest(),
            right_jumps={str(k):v for k,v in jumps.items()},requested_coefficients=count,
            original_frame_errors=0,child_pair_errors=0)
def main():
    src=source()
    fast='--fast' in sys.argv
    design=run(extras())
    capture={t:dict(count=0,parts=[]) for t in (0,1,2,3,6,9,12,13,14,16)} if not fast else None
    local=run(small(src),capture)
    print('VERIFIED discrepancy',local,flush=True)
    if fast:return
    g=read(ROUND/'receipts'/'sweep.json')['VERIFIED']
    for k,z in (('local',local),('designed',design)):
        for f in ('frame_sha','final_DQ_sha','right_jumps','rows'):assert z[f]==g[k][f]
    table=ranks(capture)
    print('VERIFIED affine',[(a['step'],a['triple_rank'],a['plus_D1_rank'],a['truncated_current_rank']) for a in table])
    write('window',dict(scope='Word-level direct update with original E intact. Recover both right Padé polynomials and the original cut using only terminal D,Q. Sample ranks lower-bound simultaneous affine readout only.',
         weighted=102400,historical=14,source_hash=sha(src),local=local,designed=design,rank_witnesses=table),
         dict(complete_Q=None,charged_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
