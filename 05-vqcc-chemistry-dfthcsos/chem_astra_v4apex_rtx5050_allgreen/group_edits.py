# SPDX-License-Identifier: Apache-2.0
"""Greedy exact interactions between proposed five-word edits.
The projected residual and Gram matrices are updated after every accepted
projector change. Full FP64 reconstruction confirms each simultaneous batch.
"""
from mixed_cpu import *
from affine import STEP
from time import perf_counter
def tilted(inputs,mat):
    raw,fixed=inputs
    S=dm.symmetric_from_lower(fixed["Hsym_lower"],N).astype(float)
    beta=float(fixed["H1_I"].item())-np.trace(S)/2
    base=raw["h1_thc"]-.5*raw["electrons"]*S+beta*np.eye(N)
    g0=dm0=__import__('readback').ref.UPPER_ENERGY-raw["ecore"]+raw["electrons"]*beta
    pack=lambda v:v[I,J]*SC
    x=pack(1.5*np.eye(N))
    last,k,a=x,0,pack(base)
    for it in range(2200):
        d,v=np.linalg.eigh(unpack(x-(a+mat@x)/7.5))
        z=pack((v*d.clip(0,2))@v.T)
        diff=z-last
        if (x-z)@diff>0: k=0
        x,last,k=z+(k/(k+3))*diff,z,k+1
        if it>15 and np.linalg.norm(diff)<1.e-9: break
    d=last
    gap=g0-2*np.minimum(np.linalg.eigvalsh(base+unpack(mat@d)),0).sum()+.5*d@mat@d
    tilt=max(0.,2*(gap-3.914912)/(d@d))
    assert abs(gap-4.080728572423368)<1.e-7
    return mat+np.outer(d,d)*(tilt/(d@d))

def select(q,w,tree,u,y,res,trial,gain,batch):
    flat=gain.ravel()
    ids=np.flatnonzero(flat>1.e-19)
    ids=ids[np.argsort(-flat[ids],kind="stable")[:batch]]
    loc=ids//15; block=ids%15
    turns=q[loc].copy()
    a=np.arange(len(ids))[:,None]; b=5*block[:,None]+np.arange(5)
    turns[a,b]=trial[loc[:,None],b]
    # Let d be the projector difference, and c the corresponding column of
    # group coefficients. A one-row change gives Y' = Y + c d^T.
    d=proj(decode(turns,tree))-proj(u[loc])
    c=np.zeros((len(loc),len(w),w.shape[2]))
    c[np.arange(len(loc)),loc//w.shape[1]]=w.reshape(-1,w.shape[-1])[loc]
    c=c.reshape(len(loc),y.shape[0])
    a=c@y
    ar=c@c.T
    aa=a@a.T; ad=a@d.T; dd=d@d.T
    rd=res@d.T
    drd=d@rd
    lin=(a*rd.T).sum(1)
    mu=ar.diagonal()
    d2=dd.diagonal()
    use=np.ones(len(loc),bool)
    applied=[]
    total=0.
    while use.any():
        x=ad.diagonal()
        changes=4*lin+2*mu*drd.diagonal()+2*aa.diagonal()*d2+2*x*x+4*mu*x*d2+mu**2*d2**2
        changes[~use]=np.inf
        j=np.argmin(changes)
        if changes[j]>=-1.e-15: break
        use[loc==loc[j]]=False
        applied.append(j)
        total+=changes[j]
        # R' = R + a_j d_j^T + d_j a_j^T + mu_j d_j d_j^T.
        # All remaining a_i gain (c_i.c_j) d_j.
        z=dd[j]; p=ad[j].copy(); r=ad[:,j].copy(); t=ar[:,j]
        lin+=aa[:,j]*z+r*(p+mu[j]*z)
        vw=np.outer(p+.5*mu[j]*z,z)
        drd+=vw+vw.T
        lin+=t*drd[j]
        vw=np.outer(t,r+.5*d2[j]*t)
        aa+=vw+vw.T
        ad+=np.outer(t,z)
    qnew=q.copy()
    if applied: qnew[loc[applied]]=turns[applied]
    return qnew,len(applied),total

def improve(k,mat,goal,root):
    q,w,tree,parts,masks,order=prepare(k)
    start=perf_counter()
    for it in range(40):
        u,y,res,e=data(q,w,tree,goal)
        g,h=gradient(q,w,tree,u,y,res)
        trial,take,prices=proposal(q,w,g,h,parts,masks,1.015 if it<13 else 1.001,False)
        assert np.array_equal(take,np.arange(len(q)))
        z,n,gain=select(q,w,tree,u,y,res,trial,prices,235 if it<20 else 350)
        if n==0: break
        e2=data(z,w,tree,goal)[3]
        assert abs(e2**2-e**2-gain*1.e6)<1.e-6 and e2<e
        e_raw=data(z,w,tree,mat)[3]
        print(k,it,n,round(e,8),round(e2,8),round(e_raw,8),round(perf_counter()-start,2),flush=True)
        for p,m in zip(parts,masks):
            j=p['j']
            assert np.array_equal(parity(z[:,5*j:5*j+5],p["P"]),address(N,len(z),m))
        q=z
        if e-e2<.000015: break
    score=data(q,w,tree,mat)[3]
    assert np.array_equal(q>>6,(q>>5)&1)
    sha=states.save(root/f"k{k}",q=q,w=w,source_indices=order,edges=tree)
    print("final",k,score,sha,flush=True)
    return dict(k=k,e2_mHa=score,sha256=sha,seconds=perf_counter()-start)

if __name__=="__main__":
    root=HERE/"runs/B28/group_edits"
    root.mkdir(exist_ok=False)
    inputs=load()
    mat=matrix(inputs)
    goal=tilted(inputs,mat)
    results=[improve(k,mat,goal,root) for k in (14,15,16)]
    (root/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    assert "torch" not in __import__("sys").modules
