# SPDX-License-Identifier: Apache-2.0
"""Characteristic-two projective coordinates on the eight designated RS joins."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import five as j
import json
from functools import lru_cache
import numpy as np


def prepare(d,q,e):
    # S=(E+z^2*q*E^2)/D. D[0]=1 on the active path.
    assert (d[0]==1).all()
    g=e.copy()
    for i in range(16):
        lo=2+2*i
        m=min(len(q),34-lo)
        g[lo:lo+m]^=j.mul(q[:m],j.sq(e[i]))
    s=j.ag.solve(g,d,34)
    # Check the triangular inverse with the restored low coefficients.
    back=j.prod(d,s)[:34].copy()
    for i in range(16):
        lo=2+2*i
        m=min(len(q),34-lo)
        back[lo:lo+m]^=j.mul(q[:m],j.sq(back[i]))
    j.eq(back,e)
    return s


def gemv(w,x):
    # Fixed K-linear map. No assertion about its reversible implementation.
    return np.bitwise_xor.reduce(j.mul(w[:,:,None],x[None,:,:]),axis=1)


@lru_cache(None)
def evaluation(n):
    points=np.arange(n,dtype=np.int32)
    v=np.ones((n,n),dtype=np.int32)
    for i in range(1,n):
        v[:,i]=j.mul(v[:,i-1],points)
    aug=np.concatenate((v,np.eye(n,dtype=np.int32)),axis=1)
    for i in range(n):
        assert aug[i,i]!=0
        aug[i]=j.mul(aug[i],j.I[aug[i,i]])
        c=aug[:,i:i+1].copy()
        c[i]=0
        aug^=j.mul(c,aug[i:i+1])
    j.eq(aug[:,:n],np.eye(n,dtype=np.int32))
    dual=aug[:,n:].T.copy()
    j.eq(gemv(v,dual.T),np.eye(n,dtype=np.int32))
    return v,dual,points


def parity_map(w,s,t,n,full):
    # w_i=A_i^2. The case dimension is last throughout.
    # full=False omits the occupied input pair(s). Never overwrite the prefix.
    out=np.empty_like(s[:n])
    count=0
    if n==2:
        m=t+int(full)
        for p in (0,1):
            out[p]=np.bitwise_xor.reduce(j.mul(w[t::-1][:m],s[p:2*m:2]),axis=0)
            count+=m
    else:
        assert n==4
        m=t+int(full)
        v,dual,points=evaluation(m+1)
        weight=gemv(dual,w[t+1::-1][:m+1])
        for p in (0,1):
            q=gemv(v[:,:m],s[p:2*m:2])
            values=j.mul(weight,q)
            out[2+p]=np.bitwise_xor.reduce(values,axis=0)
            out[p]=np.bitwise_xor.reduce(j.mul(points[:,None],values),axis=0)
            count+=m+1
            if full:
                out[2+p]^=j.mul(w[0],s[2*t+2+p])
                count+=1
    return out,count


def middle(w,s,t,m,used):
    # Independent dot products, also for the old prefix continued past its cut.
    z=np.empty_like(s[:2*m])
    for i in range(m):
        for p in (0,1):
            z[2*i+p]=np.bitwise_xor.reduce(
                j.mul(w[t+i::-1][:used],s[p:2*used:2]),axis=0)
    return z


def unproject(a,z):
    # Schoolbook, reusing the supplied reciprocal.
    r=j.I[a[0]]
    y=z.copy()
    for i in range(len(y)):
        for b in range(i):
            y[i]^=j.mul(a[i-b],y[b])
        y[i]=j.mul(y[i],r)
    return y


def undo(a,y,bias):
    u=j.prod(a[:len(y)],y)[:len(y)]^bias
    inv2=j.sq(j.I[a[0]])
    u[:2]=j.mul(u[:2],inv2)
    if len(y)==4:
        u[2:]=j.mul(inv2,u[2:]^j.mul(u[:2],j.sq(a[1])))
    return u


def reciprocal_pair(z):
    assert (z[0]!=0).all()
    r=j.I[z[0]]
    return np.stack((r,j.mul(j.sq(r),z[1])))


def move(a,b,f,z,extra,step,nextstep):
    # U = old projected residual continued using zeros beyond the old window.
    # The continuation is an explicit side input. Only f[0], then f[1] are hot.
    U=np.concatenate((z,extra))
    m=step+nextstep
    r=j.ag.solve(b[:2*m-2],a,2*m-2)
    F=np.concatenate((f[0],r))
    w=j.sq(F[:m])
    K=np.empty_like(U)
    K[:2]=0
    for i in range(1,m):
        K[2*i:2*i+2]=F[2*i:2*i+2]
        for b0 in range(i+1):
            K[2*i:2*i+2]^=j.mul(w[b0],U[2*(i-b0):2*(i-b0)+2])
    if step==1:
        return K[2:],r
    g=j.sq(f[1])
    return U[:2*nextstep]^j.mul(g[0],K[4:])^j.mul(g[1],K[2:-2]),r


def det(u,v):
    return j.mul(u[0],v[1])^j.mul(u[1],v[0])


def tests_of_access(s):
    # Actual determinants of the formal perturbation maps. No synthetic row
    # is counted as a weighted, historical or directed sample.
    a,b,c,d=s[:2],s[2:4],s[4:6],s[6:8]
    d2=det(b,a)
    d4=j.sq(det(c,a))^j.mul(d2,det(c,b)^det(d,a))
    return d2!=0,d4!=0


def binary_rank(w):
    # Affine over F2; remove the constant row of evaluations by centering.
    x=(w^w[:,:1]).astype(np.uint16)
    bits=(x[:,None,:]>>np.arange(12,dtype=np.uint16)[:,None])&1
    mat=np.packbits(bits.reshape(-1,w.shape[1]),axis=1,bitorder='little')
    piv={}
    for row in mat:
        i=int.from_bytes(row.tobytes(),'little')
        while i:
            r=i.bit_length()
            if r not in piv:
                piv[r]=i
                break
            i^=piv[r]
    return len(piv)


def rank_k(mat):
    x=mat.copy().astype(np.int32)
    r=0
    for i in range(x.shape[1]):
        p=np.flatnonzero(x[r:,i])
        if not len(p):
            continue
        q=int(r+p[0])
        x[[r,q]]=x[[q,r]]
        x[r]=j.mul(x[r],j.I[x[r,i]])
        if r+1<len(x):
            x[r+1:]^=j.mul(x[r+1:,i:i+1],x[r])
        r+=1
        if r==len(x):
            break
    return r


def occupancy(a,b,s,t,bias,look,r):
    state=np.concatenate((a,b,s[2*t:],j.I[a[:1]]))
    assert len(state)==72
    return {name:binary_rank(np.concatenate((state,v))) for name,v in
            [('base',s[:0]),('with_offset',bias),('with_lookahead',look),
             ('with_ratio_jet',r),('with_both',np.concatenate((look,r))),
             ('with_prefix',s[:2*t])]}


def sample_ranks(samples):
    # 2,048 aligned cases from the same IDs in all three witnesses.
    x=np.concatenate(samples,axis=1)[:,:2048]
    assert x.shape==(117,2048)
    s,w=x[:34],x[34:]
    drop=np.cumsum([0]+[k-18+j.WIDTH[k]//2 for k in j.CUTS[:-1]])
    wo=np.delete(w,drop,axis=0)
    one=np.ones_like(s[:1])
    return dict(cases=x.shape[1],sha=j.sha(x.astype(np.uint16)),
                with_constant={name:rank_k(np.concatenate((one,a))) for name,a in
                               [('weights',w),('offset_weights',wo),('series',s),
                                ('both',x)]})


def cost(k):
    t=k-18
    n=j.WIDTH[k]
    d=n//2
    o=2*(t+d-1)
    full=2*(t+2*d-1)
    h=2 if n==2 else 6
    convert=n*(n+1)//2
    return dict(offset=o,full=full,inverse_to_prepared=o+h,
                to_original_y=convert,from_original_y=convert,
                total_fwd_excluding_setup=full+convert,
                total_inv_excluding_setup=o+h+convert)


def move_cost(k,nextk):
    d=j.WIDTH[k]//2
    e=j.WIDTH[nextk]//2
    m=d+e
    jet=2*m-2
    return dict(lookahead_words=2*e,ratio_words=jet,
                first=2*sum(i+1 for i in range(1,m)),
                second=0 if d==1 else 4*e,
                ratio_school=jet*(jet+1)//2)

def run():
    N=103078
    ans=np.empty((26,N),dtype=np.uint16)
    restored=np.empty_like(ans)
    active=np.zeros((8,N),dtype=np.uint8)
    counts={k:dict(active=0,disabled=0,disabled_occupied=0,
                   first_pivot=0,second_pivot=0,shift_nonsingular=0)
            for k in j.CUTS}
    ops={k:cost(k) for k in j.CUTS}
    edges={k:dict(next=v,cases=0,**move_cost(k,v))
           for k,v in zip(j.CUTS,j.CUTS[1:])}
    samples=[]
    ranks={k:[] for k in (24,25,27)}
    seen=chosen=0
    for pos,v in j.batches5():
        assert pos==seen
        length=len(v['level'])
        seen+=length
        ok0=v['level']>=22
        s=np.zeros_like(v['e'])
        if ok0.any():
            u0=j.subset(v,ok0)
            s[:,ok0]=prepare(u0['d'],u0['q'],u0['e'])
        dets=tests_of_access(s)
        ids=np.flatnonzero(v['level']>=33)[:max(0,2048-chosen)]
        chosen+=len(ids)
        packed=[s[:,ids]]
        previous=None
        for row,k in enumerate(j.CUTS):
            sel=v['level']>=k
            loc=np.flatnonzero(sel)
            active[row,pos:seen]=sel
            t=k-18
            h=2*t
            n=j.WIDTH[k]
            d=n//2
            raw=v['e'][h:h+n]
            st=counts[k]
            st['active']+=len(loc)
            st['disabled']+=length-len(loc)
            st['shift_nonsingular']+=int((dets[d-1]&sel).sum())
            st['disabled_occupied']+=int((~sel&np.any(raw!=0,axis=0)).sum())
            output=raw.copy()
            back=raw.copy()
            if len(loc):
                u=j.subset(v,sel)
                a,b,T,y=j.site(u,k)
                j.eq(T,raw[:,sel])
                w=j.sq(a)
                z0=s[:,sel]
                if len(ids):
                    packed.append(w[:t+d,np.searchsorted(loc,ids)])
                z,nm=parity_map(w,z0,t,n,True)
                bias,no=parity_map(w,z0,t,n,False)
                assert nm==ops[k]['full'] and no==ops[k]['offset']
                j.eq(bias,middle(w,z0,t,d,t))
                fwd=unproject(a,z)
                j.eq(fwd,y)
                output[:,sel]=fwd
                x=undo(a,fwd,bias)
                j.eq(x,z0[h:h+n])
                # Setup and its inverse are tested independently on the full
                # active block. The local inverse returns prepared words.
                back[:,sel]=x
                if previous is not None:
                    j.eq(previous[0],loc)
                    j.eq(previous[1],bias)
                # Is the next f derivable, including the boundary of the branch?
                m=u['level']>=k+1
                assert np.array_equal(m,z[0]!=0)
                st['first_pivot']+=int(m.sum())
                if m.any():
                    p=reciprocal_pair(z[:2,m])
                    j.eq(p,u['f'][t][:,m])
                    if d==2:
                        r0=j.ag.solve(b[:2,m],a[:2,m],2)
                        z1=j.mul(j.sq(p[0]),z[2:,m])^j.mul(j.sq(p[1]),z[:2,m])^r0
                        q=u['level'][m]>=k+2
                        assert np.array_equal(q,z1[0]!=0)
                        st['second_pivot']+=int(q.sum())
                        if q.any():
                            j.eq(reciprocal_pair(z1[:,q]),u['f'][t+1][:,m][:,q])
                if k in edges:
                    edge=edges[k]
                    nx=edge['next']
                    take=u['level']>=nx
                    jj=loc[take]
                    edge['cases']+=len(jj)
                    if len(jj):
                        e=j.WIDTH[nx]//2
                        # Additional coefficients from the unavailable old prefix.
                        extra=middle(w[:,take],z0[:,take],t+d,e,t+d)
                        aa,bb=a[:,take],b[:,take]
                        pred,r=move(aa,bb,u['f'][t:t+d,:,take],
                                    z[:,take],extra,d,e)
                        previous=(jj,pred)
                        if k in ranks and len(ids):
                            ix=np.searchsorted(jj,ids)
                            ranks[k].append((aa[:,ix],bb[:,ix],s[:,ids],
                                             bias[:,np.searchsorted(loc,ids)],
                                             extra[:,ix],r[:,ix]))
                    else:
                        previous=None
            wanted=raw.copy()
            wanted[:,sel]=v['Y'][h-8:h-8+n,sel]
            j.eq(output,wanted)
            wanted[:]=raw
            wanted[:,sel]=s[h:h+n,sel]
            j.eq(back,wanted)
            j.eq(output[:,~sel],raw[:,~sel])
            j.eq(back[:,~sel],raw[:,~sel])
            ans[h-8:h-8+n,pos:seen]=output
            restored[h-8:h-8+n,pos:seen]=back
        if len(ids):
            samples.append(np.concatenate(packed))
    assert seen==N and chosen==2048
    for k,obj in edges.items():
        assert obj['cases']==counts[obj['next']]['active']
    tabs={}
    for k,parts in ranks.items():
        a,b,s,o,L,r=[np.concatenate(x,axis=1) for x in zip(*parts)]
        tabs[k]=occupancy(a,b,s,k-18,o,L,r)
    cohorts={tag:dict(total=active[:,sl].shape[1],
                      active=active[:,sl].sum(axis=1).tolist())
             for tag,sl in j.COHORTS.items()}
    total={key:sum(c[key] for c in ops.values()) for key in ops[22]}
    assert total['full']==176 and total['offset']==150
    assert total['inverse_to_prepared']==186
    shift=sum(min(18,32-2*i) for i in range(16))
    div=sum(34-u for u in range(1,19))
    setup=shift+div
    assert setup==657
    ver=dict(scope='Word identities on continuous unit paths only. No gate or external verification.',
             N=N,cuts=list(j.CUTS),cohorts=cohorts,sites=counts,
             active_site_cases=int(active.sum()),disabled_site_cases=int(active.size-active.sum()),
             checked_site_cases=int(active.size),mismatches=0,
             output_sha=j.sha(ans),prepared_restore_sha=j.sha(restored),
             active_sha=j.sha(active),rank_K=sample_ranks(samples),
             rank_F2_first_2048_aligned=tabs,
             schoolbook_setup_M_each_direction=dict(q_times_square=shift,D_triangular=div,total=setup),
             parity_map_M=ops,sum_M=total,adjacent_moves=edges,
             integer_cost_scope='Field products excluding fixed linear maps. Move diagnostics are alternatives, not added to the main map.',
             complete_word_schedule_M=dict(forward=setup+total['total_fwd_excluding_setup'],
                                            inverse=setup+total['total_inv_excluding_setup']),
             gates=None,Q=None)
    pr=dict(build=False,net_saving=None,new_score=None,T=None,Q=None,
            formal_bounds_M=dict(full_separate_parity=176,offset_separate_parity=150,
                                 full_mixed_at_least=93,offset_mixed_at_least=76),
            pricing_only=dict(full_separate_times_42_both=2*42*176,
                              mixed_offset_times_42_both=2*42*76,
                              room_below_290=j.room5(290),
                              room_with_old_triangles=j.room5(290)-7752),
            scope='Bilinear in the specified squared coefficients and common series, fixed linear output. Formal family, not a bound for the benchmark.',
            missing=['Live access to the consumed S prefix or the extra moving pairs',
                     'Changing row I/O, coherent control, early termination, phase, scratch, cleanup and peak'])
    hand=dict(track='astra_jet',
              scope='F-adic jets, projected parity and moving offsets on the eight ordinary RS joins',
              verified=dict(rows=seen,active_sites=ver['active_site_cases'],errors=0,
                            aligned=cohorts['all']['active'][-1],words_M=total,
                            common_setup_M_each=setup,k25=counts[25],rank25=tabs[25]),
              projected=pr,missing=pr['missing'],build=False,net_saving=None)
    for path,doc in [('receipt.json',dict(VERIFIED=ver,PROJECTED=pr)),('handoff.json',hand)]:
        Path(path).write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print('VERIFIED',ver['active_site_cases'],ver['rank_K'],tabs,flush=True)
    print('WORDS',total,ver['complete_word_schedule_M'],'NO BUILD',flush=True)


if __name__=='__main__':
    run()
