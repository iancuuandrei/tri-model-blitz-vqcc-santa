# SPDX-License-Identifier: Apache-2.0
"""Retain each existing transition's mixed subspace. Beam over cheap codeword
changes with an exact final remaining syndrome. Adjacent edges move as a unit."""
from wave141 import *
from m22 import project22
import wave141 as wave
from bound141 import probe,bound
locks=[4,5,7,8,10,12,14]
def sidegroups(k,locked):
    a,b=k-1,k
    while a in locked:a-=1
    while b+1 in locked:b+=1
    return list(range(a,k)),list(range(k,b+1))
def evalcost(q,g,h,cols):
    v=np.arange(64)[None,:]
    total=0.
    for j in cols:
        x=q[:,j,None].astype(int)&63
        d=(((x^v)^32)-32)-((x^32)-32)
        a=h[:,j,None]*d*d
        total=total+np.maximum(.08*a,a+g[:,j,None]*d)
    return total
def combine(q,g,h,left,right):
    n=len(q)
    costs=np.empty((n,5,64))
    corr=np.empty((n,5,64),dtype='u1')
    for l in range(5):
        a,b=[evalcost(q,g,h,[5*t+l for t in s]) for s in (left,right)]
        for d in range(64):
            v=a+b[:,np.arange(64)^d]
            corr[:,l,d]=v.argmin(1)
            costs[:,l,d]=v.min(1)
    return costs,corr
def apply(q,left,right,d,corr):
    result=q.copy()
    for l in range(5):
        a=corr[np.arange(len(q)),l,d[:,l]]
        for tt,z in [(left,a),(right,a^d[:,l])]:
            for j in tt:result[:,5*j+l]^=z^((z&32)<<1)
    return result
def delta(q,k):return q[:,5*k-5:5*k]^q[:,5*k:5*k+5]
def protect(q,new,k,locked):
    assert np.array_equal(parity(q),parity(new))
    for j in locked:
        if j!=k:assert np.array_equal(delta(q,j),delta(new,j))
def bank_kernel(d):
    # All in-bank changes are expressed in the 20-dimensional code recovered
    # directly from the actual words. No imported parity target is assumed.
    groups=(d[:1472].reshape(92,16,5)&63).astype('i8')
    mixed=(groups^groups[:,:1]^groups[:1]^groups[:1,:1])@(1<<np.arange(0,30,6))
    piv={}
    for x in mixed.ravel().tolist():
        while x:
            t=x.bit_length()
            if t not in piv:piv[t]=x;break
            x^=piv[t]
    assert len(piv)==20,len(piv)
    allw=np.array([0],'i4')
    for v in piv.values():allw=np.r_[allw,allw^np.int32(v)]
    return allw
def sparse_codes(allw):
    active=sum(((allw>>s)&63)!=0 for s in range(0,30,6))
    return allw[active<=3]
def bits(x):
    return ((x[...,None]>>np.arange(0,30,6,dtype='i4'))&63).astype('u1')
def repair(d,costs,code,L):
    # Omit 15 or both 14 and 15. Use low-cost bank updates plus
    # a free last step in the entire original subspace to complete parity.
    width=16 if L==14 else 8
    groups=np.arange(1472).reshape(92,width,-1).transpose(0,2,1).reshape(-1,width)
    full=code
    code=sparse_codes(full)
    lut=bits(code)
    flipped=np.zeros(len(d),'i4')
    raw=(d.astype('i4')&63)@(1<<np.arange(0,30,6,dtype='i4'))
    opts=np.empty((1472,48),'i4')
    prices=np.empty((1472,48))
    for lo in range(0,1472,64):
        hi=min(lo+64,1472)
        pay=sum(costs[lo:hi,j][:,lut[:,j]] for j in range(5))
        idx=np.argpartition(pay,47,axis=1)[:,:48]
        opts[lo:hi]=code[idx];prices[lo:hi]=np.take_along_axis(pay,idx,axis=1)
    # The low-only word offset need not lie in the mixed code. In each
    # parity class reserve one common row position for its affine coset.
    # This keeps the mixed span identical across banks even after repair.
    for cls in range(16//width):
        cols=groups[cls::16//width]
        offset=np.bitwise_xor.reduce(raw[cols[0]])
        alt=sparse_codes(full^offset)
        lu=bits(alt)
        best=None
        for pos in range(width):
            targets=cols[:,pos]
            pay=sum(costs[targets,j][:,lu[:,j]] for j in range(5))
            val=float(np.sum(pay.min(1)))
            if best is None or val<best[0]:best=val,targets,pay
        _,targets,pay=best
        idx=np.argpartition(pay,47,axis=1)[:,:48]
        opts[targets]=alt[idx]
        prices[targets]=np.take_along_axis(pay,idx,axis=1)
    for rows in groups:
        goal=np.bitwise_xor.reduce(raw[rows])
        if not goal:continue
        order=rows[np.argsort(-costs[rows].sum((1,2)))]
        # Optimistic per-lane completion cost allowing independent changes.
        lb=np.zeros((width,5,64))
        lb[-1]=costs[order[-1]]
        X=np.arange(64)[:,None]^np.arange(64)
        for i in range(width-2,0,-1):
            lb[i]=(lb[i+1][:,X]+costs[order[i],:,None,:]).min(2)
        st=np.array([goal],'i4');v=np.zeros(1)
        paths=np.zeros((1,width),'i4')
        for i,r in enumerate(order[:-1]):
            rest=(st[:,None]^opts[r]).ravel()
            val=(v[:,None]+prices[r]).ravel()
            pred=val.copy()
            for l in range(5):pred+=lb[i+1,l,(rest>>(6*l))&63]
            ix=np.argpartition(pred,min(255,len(pred)-1))[:256]
            ix=ix[pred[ix].argsort()]
            keep=ix[np.unique(rest[ix],return_index=True)[1]]
            keep=keep[pred[keep].argsort()[:72]]
            st=rest[keep];v=val[keep]
            paths=paths[keep//48]
            paths[:,i]=opts[r,keep%48]
        paths[0,-1]=st[0]
        flipped[order]=paths[0]
    assert not np.bitwise_xor.reduce((raw^flipped)[groups],axis=1).any()
    return bits(flipped)
def old(t,k,gh):
    q,e,w,o=t
    left,right=sidegroups(k,locks)
    costs,corr=combine(q,*gh,left,right)
    d=delta(q,k)
    code=bank_kernel(d)
    for L in (14,13):
        dd=repair(d,costs,code,L)
        q1=apply(q,left,right,dd,corr)
        protect(q,q1,k,locks)
        yield 20,L,(q1,e,w,o)
def bridge(t,k,gh):
    q,e,w,o=t
    left,right=sidegroups(k,locks)
    # Impose the new transition on its endpoints. Propagate its XOR changes
    # across each locked connected component, retaining every old delta.
    costs,corr=combine(q,*gh,left,right)
    for m,L in [(20,14),(20,13),(22,14),(22,13)]:
        func=project22 if m==22 else f.project_coset_dp_suite
        tmp,_=func(q,w,*gh,[k],m,L,allow_perm=False)
        dd=(delta(q,k)^delta(tmp,k))&63
        q1=apply(q,left,right,dd,corr)
        protect(q,q1,k,locks)
        yield m,L,(q1,e,w,o)
def main():
    wave.start=time.monotonic();wave.inp=rawinit();wave.jfile='upgrades.json'
    rows=json.loads(Path(wave.jfile).read_text()) if Path(wave.jfile).exists() else []
    t=load(cases['134'])
    gh=f.compute_exact_gh_cpu(*t)
    Z=probe(t)
    for k in [8,7,5,4,13,11,9,6]:
        func=old if k in locks else bridge
        for m,L,pp in func(t,k,gh):
            name=f'134_B{k}_m{m}_L{L}'
            if any(z['name']==name for z in rows):continue
            spec=sorted(set(locks+[k]))
            st=f.verify_structure(pp[0],spec)
            assert st[f'B{k}']['m']==m and st[f'B{k}']['L']==L
            direct=f.eval_exact_lowmem(*pp)
            print('projected',name,direct,flush=True)
            lb=bound(pp,Z) if direct['e2_mHa']>23 and k not in locks and (m,L)!=(20,14) else 0.
            if lb>20.01:
                assert not log(name,pp,rows,dict(locked=locks,kind='span-screen',parent='134',attempt=[k,m,L],structure=st,projected=direct,span_lb_mHa=lb))
                continue
            tt,info=refit(pp,spec)
            protect(t[0],tt[0],k,locks)
            assert f.verify_structure(tt[0],spec)==st
            log(name,tt,rows,dict(locked=locks,kind=func.__name__,parent='134',attempt=[k,m,L],structure=st,projected=direct,**info))
if __name__=='__main__':main()


