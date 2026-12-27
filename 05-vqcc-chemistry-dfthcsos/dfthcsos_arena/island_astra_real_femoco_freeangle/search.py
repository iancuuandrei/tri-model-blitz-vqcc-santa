# SPDX-License-Identifier: Apache-2.0
"""Fit real factors and choose an exact grid representation for the compiler."""
from training import *
from oracle import plan,fold_batch
from costs_prepare import SpinFreeData_V1
import json

def jacobi(w,o,sweeps=4):
    # For a pair of rows x,y, scan rotations that put a coefficient at
    # zero. Update the piecewise-linear l1 sums by sorted prefix sums and
    # retain a rotation only if it reduces the true squared l1 objective.
    a=np.concatenate((w,(o+w.sum(1))[:,None]),axis=1).transpose(0,2,1).copy()
    size=a.shape[1]
    which=np.arange(size+size%2)
    for it in range(sweeps):
        for turn in range(len(which)-1):
            p,q=which.reshape(2,-1)
            q=q[::-1]
            use=(p<size)&(q<size)
            i,j=p[use],q[use]
            x,y=a[:,i],a[:,j]
            # theta from zero to pi/2. For each nonzero (x,y) one of
            # x*c+y*s and y*c-x*s changes sign.
            sx=np.where(x!=0,np.sign(x),np.sign(y))
            sy=np.where(y!=0,np.sign(y),-np.sign(x))
            flip=(x*y<0)
            sn=np.where(flip,abs(x),abs(y))
            cs=np.where(flip,abs(y),abs(x))
            order=np.argsort(sn/(cs+1.e-35),axis=2)
            def seq(v):
                return np.take_along_axis(v,order,axis=2)
            def accum(v,which):
                return v.sum(2,keepdims=True)-2*np.cumsum(seq(v*which),axis=2)
            u,v=seq(cs),seq(sn)
            n1=accum(x*sx,flip)*u+accum(y*sx,flip)*v
            n2=accum(y*sy,~flip)*u-accum(x*sy,~flip)*v
            before=abs(x).sum(2)**2+abs(y).sum(2)**2
            value=(n1*n1+n2*n2)/np.maximum(u*u+v*v,1.e-80)
            value[(u*v)==0]=np.inf
            p0=value.argmin(2)[:,:,None]
            co=np.take_along_axis(u,p0,axis=2)
            si=np.take_along_axis(v,p0,axis=2)
            norm=np.maximum(np.hypot(co,si),1.e-40)
            co,si=co/norm,si/norm
            left,right=co*x+si*y,co*y-si*x
            accept=((abs(left).sum(2)**2+abs(right).sum(2)**2<before)&(norm[:,:,0]>1.e-38))
            a[:,i]=np.where(accept[:,:,None],left,x)
            a[:,j]=np.where(accept[:,:,None],right,y)
            which[1:]=np.roll(which[1:],1)
    return a[:,:,:-1].transpose(0,2,1),a[:,:,-1]-a[:,:,:-1].sum(2)

def layout_cost(r,b,c,bits,j,t,anc=56):
    model=SpinFreeData_V1(r,b,c,76,10,bits)
    p=model.outer_state_prep_qubit_cost()
    q=model.inner_state_prep_qubit_cost()
    return dict(toffoli=2*t+model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations(),
                qubits=p["persistent"]+q["persistent"]+bits*j+max(anc,p["temporary"],q["temporary"]))

def adjust(data,x,w,o,res):
    # Scaling the factors tunes the gap. Its change to the full 4-index
    # residual is a quadratic in scale^2 - 1. Never relax the real gates.
    g=data["v"]+res
    rg=np.sum(res*g)
    gg=np.sum(g*g)
    rr=np.sum(res*res)
    lo,hi=.9995,1.0005
    for _ in range(25):
        mid=(lo+hi)*.5
        if summary(data,x*mid,w*mid,o)["E_gap"]>3.9158:
            lo=mid
        else:
            hi=mid
    best=(np.inf,1.)
    for t in np.linspace(1.,lo,24):
        d=t*t-1.
        err=np.sqrt(rr+2*d*rg+d*d*gg)
        if err>.019975: continue
        m=summary(data,x*t,w*t,o)
        if m["E_gap"]>3.915 and m["lambda_eff"]<best[0]:
            best=(m["lambda_eff"],t)
    return best[1]

def one_words(data,x,o,z,edges,bits,sync):
    # Match the one-body rows to the 76 fixed high-face entries. They have
    # considerable rounding slack even after the modular constraint.
    h,ev,q=one(data,x,o)
    base=encode(q,edges,bits)
    req=z[2048-76:2048]
    mod=1<<sync
    delta=(req[None]-base[:,None]+mod//2)%mod-mod//2
    table=(base[:,None]+delta)%(1<<bits)
    dec=decode(table.reshape(-1,75),edges,bits).reshape(76,76,76)
    cost=(1-np.einsum('ijk,ik->ij',dec,q)**2)*ev[:,None]**2
    i,j=linear_sum_assignment(cost)
    onez=np.empty_like(base)
    onez[j]=table[i,j]
    return onez,float(error1(onez,edges,bits,h,ev,q))

def select_free(z,cp,e,bits,sync,fraction):
    # Identify an explicitly affordable pool of terminal subtrees. Alter
    # only vanishingly small incoming amplitudes. Preserve the low bits by
    # permitting the opposite face to adapt on free coordinates instead.
    zz=z.copy()
    has_child=np.array([any(c in edge for edge in e[k+1:]) for k,(p,c) in enumerate(e)])
    last=np.array([any(p in other for other in e[k+1:]) for k,(p,c) in enumerate(e)])
    amp=np.zeros((len(z),76))
    amp[:,0]=1
    dist=np.full(z.shape,np.inf)
    change=np.zeros_like(z)
    for k,(p,c) in enumerate(e):
        v=z[:,k]*(2*np.pi/(1<<bits))
        q=1<<(bits-2)
        d=((z[:,k]+q//2)%q)-q//2
        ok=np.where(((z[:,k]-d)//q)%2==0,has_child[k],last[k])
        use=ok&(d!=0)&(d%(1<<sync)==0)
        dist[use,k]=abs(amp[use,p]*np.sin(d[use]*2*np.pi/(1<<bits))*cp[use])
        change[:,k]=d
        amp[:,c]=amp[:,p]*np.sin(v)
        amp[:,p]*=np.cos(v)
    order=np.argsort(dist.ravel())
    chosen=order[np.cumsum(dist.ravel()[order]**2)<fraction**2]
    zz.ravel()[chosen]=(zz.ravel()[chosen]-change.ravel()[chosen])%(1<<bits)
    return zz

def fit(data,c=32,cutoff=1.e-5,free=.00065,bits=12,sync=2):
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    z=encode(u,e,bits)
    groups,rows=pair_rows(u,w,z,e,bits,sync)
    order=(groups[:,None]*60+rows).ravel()
    u,w,o,z=apply_plan(u,groups,rows),apply_plan(w,groups,rows),o[groups],z[order]
    _,cp=leverages(u,w)
    z=sync_pairs(z,cp.ravel(),e,bits,sync)
    z=select_free(z,cp.ravel(),e,bits,sync,free)
    uq=unit(decode(z,e,bits).reshape(u.shape))
    wc,oc,ranks=compress(u,w,o,c,cutoff)
    x=factors(uq,wc)
    res=residual(data,x)
    print("Compressed",np.linalg.norm(res),summary(data,x,wc,oc))
    wc,oc=rotate(wc,oc)
    wc,oc=jacobi(wc,oc,4)
    x=factors(uq,wc)
    print("Rotated",summary(data,x,wc,oc))
    oc=tune_offset(data,x,wc,oc)
    mult=adjust(data,x,wc,oc,res)
    wc*=mult
    x=factors(uq,wc)
    onez,err1=one_words(data,x,oc,z,e,bits,sync)
    allz=np.vstack((onez,z))
    assert not np.any((allz[:len(allz)-2048]^allz[2048:])&((1<<sync)-1))
    _,care=decode(allz,e,bits,True)
    result=summary(data,x,wc,oc)
    result.update(error_1=err1,error_2=float(np.linalg.norm(residual(data,x))),
                  free=int(np.sum(~care)),rank_by_group=ranks.tolist(),scale=mult)
    print("Prepared",result)
    assert err1<.020 and result["error_2"]<.020 and result["E_gap"]>3.914898
    return dict(U=uq,W=wc,H2_I=oc+wc.sum(1),tree_edges=e,
                H1_I=data["H1_I"],Hsym_lower=data["Hsym_lower"],angle_words=allz,
                care=care,groups=groups,rows=rows),result

def save_candidate(data,c=32):
    cand,metrics=fit(data,c)
    np.savez("candidate.npz",**cand)
    tables,complete=plan(cand['angle_words'],cand['care'])
    assert np.array_equal(decode(complete,cand['tree_edges'],12,True)[0],
                          decode(cand['angle_words'],cand['tree_edges'],12,True)[0])
    counts=[]
    for delta in tables:
        obj,rank=fold_batch(delta,12,12,5,False)
        counts.append(obj.cost["CCX"])
    l=layout_cost(65,60,c,12,5,sum(counts))
    metrics.update(l,costs=counts,score=l['toffoli']*l['qubits']*metrics['lambda_eff'])
    print("Planned",counts,l,metrics["score"])
    Path("selected.json").write_text(json.dumps(metrics,indent=2))
if __name__=="__main__":
    save_candidate(get_data())
