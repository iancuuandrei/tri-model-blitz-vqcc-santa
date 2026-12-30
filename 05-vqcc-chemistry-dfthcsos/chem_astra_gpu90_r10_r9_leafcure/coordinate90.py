# SPDX-License-Identifier: Apache-2.0
"""Additional physical acceptance test. Screen angle steps after local W compensation.
Within one group put P'=P+D and C=D P^T (P P^T+rho I)^-1.
Choosing W'=(I+C)^-T W gives Y'-Y = W'^T(D-C P), exactly.
Only direct FP64 reconstruction admits the simultaneous move.
"""
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from cpu_slot90 import acquire
acquire()
from headroom90 import wait
wait(690,1350)
from physics import np,Raw,HERE,layout,tensor,proj,unpack,decode,dm,STEP,digest,savejson,Checks
from endgame import LogCPU,SimpleNamespace
from orientation import frame
from sensitivity90 import block_frame,masks

def proposals(q,w,edges,raw,rho):
    r,b,c=w.shape
    tie=layout(r,b)
    u=decode(q,edges)
    y=tensor(u,w,tie)
    e=y.T@y-raw.M
    val=float(np.vdot(e,e))
    blocks=[]
    support=sum(masks(edges))
    for g,ids in enumerate(tie):
        U=u[ids]
        theta=q[ids].astype(float)*STEP
        v,dirs=block_frame(theta,edges)
        assert np.max(abs(U-v))<1e-12
        amp=np.zeros_like(U)
        amp[:,0]=1.
        weights=np.empty((b,75))
        for k,(i,j) in enumerate(edges):
            weights[:,k]=amp[:,i]
            amp[:,j]=amp[:,i]*np.sin(theta[:,k])
            amp[:,i]*=np.cos(theta[:,k])
        tangent=dirs*weights[:,:,None]*np.sin(STEP)
        drift=(np.cos(STEP)-1)*U[:,None]*support
        moves=U[:,None]+np.concatenate((drift-tangent,drift+tangent),axis=1)
        K=(U@U.T)**2
        # The true single-step energy contains a small second-order residual
        # 2||w_i||^2 d^T E d. It is omitted only in this screen.
        P=proj(U)
        Y=y[g*c:(g+1)*c]
        A=w[g]@Y
        AA=(A*A).sum(1)
        Z=A@e
        F=unpack(Z)
        lin=np.einsum('ijk,ijk->ij',moves@F,moves)-np.einsum('ij,ij->i',P,Z)[:,None]
        pd=(moves@U.T)**2-K[:,None,:]
        coef=pd@np.linalg.inv(K+rho*np.eye(b))
        denom=1+coef[np.arange(b),:,np.arange(b)]
        T=Z@P.T
        lin=(lin-np.einsum('ijk,ik->ij',coef,T))/denom
        norm=2-2*np.einsum('ijk,ik->ij',moves,U)**2
        # C K C^T = C P D^T - rho C C^T
        norm=(norm-np.einsum('ijk,ijk->ij',coef,pd)-rho*np.einsum('ijk,ijk->ij',coef,coef))/(denom**2)
        norm=np.maximum(0,norm)
        ad=rho*np.einsum('ijk,ik->ij',coef,w[g]@w[g].T)/denom
        t2=(w[g]**2).sum(1)[:,None]
        cost=4*lin+2*(AA[:,None]*norm+ad**2)+4*t2*norm*ad+t2**2*norm**2
        j=np.argmin(cost,axis=1)
        ix=np.arange(b)
        blocks.append((cost[ix,j],j,coef[ix,j]))
        del pd,coef,dirs,moves
    return val,blocks

def sweep(q,w,edges,raw,rho,log):
    base,updates=proposals(q,w,edges,raw,rho)
    r,b,c=w.shape
    tie=layout(r,b)
    gain=np.stack([x[0] for x in updates])
    log('proposal',rho=rho,profitable=int((gain<-1.e-14).sum()),predicted_gain_mHa2=float(-np.minimum(0,gain).sum()*1e6))
    if gain.min()>=-1.e-14:return q,w,False
    for frac in [1.,.4,.15,.035]:
        count=max(1,int(np.count_nonzero(gain<-1e-14)*frac))
        cut=np.partition(gain.ravel(),count-1)[count-1]
        q1,w1=q.copy(),w.copy()
        for g,(score,index,C) in enumerate(updates):
            take=np.flatnonzero(score<=cut)
            if not len(take):continue
            co=np.zeros((b,b))
            co[take]=C[take]
            w1[g]=np.linalg.solve(np.eye(b)+co.T,w[g])
            row,col=tie[g,take],index[take]%75
            q1[row,col]=(q1[row,col].astype('i8')+np.where(index[take]<75,-1,1))%128
        y1=tensor(decode(q1,edges),w1,tie)
        e=y1.T@y1-raw.M
        val=float(np.vdot(e,e))
        log('physical',rho=rho,count=count,gain_mHa2=(base-val)*1e6,accepted=val<base)
        if val<base:return q1,w1,True
    return q,w,False

def run(name,stage,output):
    path=HERE/'runs'/name/stage
    v=json.loads((path/'report.json').read_text())
    f=path/'candidates'/v['best']/'candidate.npz'
    assert digest(f)==v['candidate_sha256']
    with np.load(f,allow_pickle=False) as z:
        q=z['angle_words'][76:]
        edges=z['tree_edges']
        w=z['W']
    log=LogCPU(path.parent/output)
    log('start',source=stage,parent=v['candidate_sha256'])
    raw=Raw()
    raw.dual()
    with Checks(log) as checks:
        eng=SimpleNamespace(raw=raw,tie=layout(*w.shape[:2]),edges=edges,log=log,checks=checks)
        for rho in [.15,.04,.01,.002]:
            q,w,ok=sweep(q,w,edges,raw,rho,log)
        rec=checks.trial(eng,'projected',q,w)
        rec['provisional_one_body']=True
        savejson(checks.path/'projected'/'dfthc_math.json',rec)
        e=rec['official']['error_2']*1000
        assert e<=v['e2_mHa']+1.e-8
        report=dict(status='proposal',source=stage,shape=list(w.shape),best='projected',e2_mHa=e,improvement=v['e2_mHa']-e,candidate_sha256=rec['archive_sha256'],provisional_one_body=True)
        savejson(log.path/'report.json',report)
        log('done',**report)
if __name__=='__main__':run(*sys.argv[1:])
