# SPDX-License-Identifier: Apache-2.0
"""GPU projection, relaxation and exact conditional low-rank weight solves."""
import json,os,sys
import numpy as np
from apex import HERE,STEP,gpu,cpu,t,splitmass,digest,layout,savejson,tensor,decode,proj,angles
from quantize import Guided
from relock import angular_costs
from v5_guided import guided_class
from tables import Checks
import states
from orientation import canonical,planted_shift,pure
from structured import VAL,EXT,quad_fit,six_project,check_six,check_quad
from v7_tools80 import modes

def block_refit(raw,u,w,log,sweeps=2):
    # For each group subtract other groups, whiten the projector basis, take
    # the leading C positive eigenvalues, then Procrustes-align copy axes.
    r,b,c=w.shape
    p=gpu(proj(u));P=p.reshape(r,b,-1)
    K=P@P.transpose(1,2)
    a,L=t.linalg.eigh(K)
    assert a.min()>-1.e-10
    inv=L*t.where(a>1.e-12,t.rsqrt(a.clamp_min(1.e-12)),0)[:,None,:]
    U=inv.transpose(1,2)@P
    H=U@gpu(raw.M)@U.transpose(1,2)
    G=(U.reshape(r*b,-1)@p.T).reshape(r,b,r,b).transpose(1,2).contiguous()
    W=gpu(w)
    Y=(W.transpose(1,2)@P).reshape(r*c,-1)
    before=float(t.linalg.vector_norm(Y.T@Y-gpu(raw.M))*1000)
    for it in range(sweeps):
        for i in range(r):
            M=G[i]@W;M[i].zero_()
            R=H[i]-(M@M.transpose(1,2)).sum(0)
            a,E=t.linalg.eigh(R)
            B=E[:,-c:]*a[-c:].clamp_min(0.).sqrt()
            A=inv[i]@B
            left,_,right=t.linalg.svd(A.T@K[i]@W[i])
            W[i]=A@(left@right)
    Y=(W.transpose(1,2)@P).reshape(r*c,-1)
    after=float(t.linalg.vector_norm(Y.T@Y-gpu(raw.M))*1000)
    assert after<=before+1.e-5,(before,after)
    log('W_exact',before=before,after=after,sweeps=sweeps)
    return cpu(W)

def lock_project(a,h,meta):
    L,m,nf=meta['L'],meta['m'],meta['nf']
    if L==6:
        x,lanes,_=six_project(a,h,m,meta['six'],rounds=3,fit_fan=False)
        check_six(x,lanes,m)
        meta['six']=lanes
        return x
    if L==12:
        x,_,_=quad_fit(a,h,m,nf,cycles=0)
        check_quad(x,m,nf)
        return x
    import chain
    q=EXT[np.rint(a).clip(-32,31).astype(int)&63]
    g=2*h*(VAL[q&63]-a)
    if 'parts' in meta:
        out=q.copy()
        for part in meta['parts']:
            v=chain.project(q,g,h,part['chains'],np.array(part['labels'],'u2'))[0]
            idx=np.isin(np.arange(75)%5,part['lanes'])
            out[:,idx]=v[:,idx]
    else:
        out=chain.project(q,g,h,meta['chains'],np.array(meta['labels'],'u2'))[0]
    chain.check(out,meta['plans'])
    return out

def recover(raw,native,log,name,source,steps='160',cycles='6',reader=None):
    prev=log.path.parent/source
    info=json.loads((prev/'report.json').read_text())
    assert digest(prev/'grid'/'state.json')==info['state']
    assert digest(prev/'plans.json')==info['plan_sha256']
    meta=json.loads((prev/'plans.json').read_text())
    z=states.read(prev/'grid')
    tree,x,w,o=[z[k] for k in ('tree','x','w','o')]
    parent=next(p for p in HERE.glob('submission_base_'+'_'.join(map(str,w.shape))+'*.npz') if digest(p)==meta['parent'])
    assert digest(parent)==meta['parent']==info['parent']
    tie=layout(len(w))[0];off=planted_shift(len(x));pure(x^off)
    sub=splitmass(tree)
    L,m,nf=meta['L'],meta['m'],meta['nf']
    head=5*(14-nf) if L!=15 else 5*meta['chains'][0]['start']
    eng=guided_class(Guided,gpu)(raw,tie,tree,w.shape[2],native,log)
    eng.replay_radius2=.0009
    th=(VAL[x[76:]&63]+off[76:])*STEP
    mask=np.zeros_like(th,bool)
    if L==6:mask[:,:20]=True
    first=x[:,:20].copy()
    baseline=th.copy()
    # Row order stays fixed through all alternating rounds and the one-body fit.
    H1=np.ones((76,75))
    if (prev/'H1.npy').is_file():H1=np.load(prev/'H1.npy',allow_pickle=False)
    score=lambda v,w:float(np.linalg.norm(v.T@v-raw.M)*1000)
    def assess(y,W):
        return score(tensor(decode((y^off)[76:],tree),W,tie),W)
    best=(assess(x,w),x.copy(),w.copy(),json.loads(json.dumps(meta)))
    log('start_grid',initial=best[0],source=source,L=L,m=m,nf=nf)
    def retain(cand,W,it):
        nonlocal best
        if L==6:assert np.array_equal(cand[:,:20],first)
        pure(cand^off)
        e=assess(cand,W)
        log('hard_wave',wave=it,e2_mHa=e,changes=int((cand!=x).sum()))
        if e<best[0]:best=e,cand.copy(),W.copy(),json.loads(json.dumps(meta))
    if L in (6,12):
        initial=block_refit(raw,decode((x^off)[76:],tree),w,log,2)
        retain(x,initial,-1)
        w=initial
    levels=np.geomspace(.04 if L==6 else .14,3.8,int(cycles))
    h=angular_costs(th,w,tree,sub)
    stiff=h>np.quantile(h,.72)
    cand=x.copy()
    for it,rho in enumerate(levels):
        h=angular_costs(th,w,tree,sub)
        hard=(VAL[cand[76:]&63]+off[76:])*STEP
        eng.bind(hard,rho*h*np.where(stiff,4.,1.)*(~mask))
        th,w,_=eng.solve(th,w,int(steps),'prox',locked=mask,check=it==0)
        a=np.vstack((VAL[x[:76]&63],th/STEP-off[76:]))
        h=angular_costs(th,w,tree,sub)
        cand=lock_project(a,np.vstack((H1,h)),meta)
        if L==15:cand[:76]=x[:76]
        elif L==12:check_quad(cand,m,nf)
        else:
            assert np.array_equal(cand[:,:20],first)
            # Apply coordinates that belong to one-body-only banks as a single block.
            # The bank crossing 76 is always solved jointly.
        if it in (len(levels)//2,len(levels)-1) and L!=15:
            hard_u=decode((cand^off)[76:],tree)
            w=block_refit(raw,hard_u,w,log,2)
        retain(cand,w,it)
        if it>=len(levels)-3:
            # Only free leader words can be fixed independently.
            se=np.where(mask[:,:head],-1.,h[:,:head])
            rank=np.argsort(-se.ravel())[:int(.45*(se>=0).sum())]
            i,j=np.unravel_index(rank,se.shape)
            mask[i,j]=True
            th[i,j]=(VAL[cand[76+i,j]&63]+off[76+i,j])*STEP
    e,x,w,meta=best
    th=(VAL[x[76:]&63]+off[76:])*STEP
    eng.bind(th,np.zeros_like(th))
    th,ww,_=eng.solve(th,w,max(500,int(steps)),'weights',locked=np.ones_like(mask))
    assert np.array_equal((np.rint(th/STEP-off[76:])%128).astype('u1'),x[76:])
    retain(x,ww,int(cycles))
    e,x,w,meta=best
    q=canonical(x,tree,off)
    y=tensor(decode(q[76:],tree),w,tie)
    o0,_=raw.offsets(y,w,steps=1100)
    from contextlib import nullcontext
    if reader is not None:
        reader.path=log.path/'candidates'
        reader.path.mkdir()
        reader.log=log
    with (nullcontext(reader) if reader is not None else Checks(log)) as reader:
        rec=reader.trial(eng,'proposal',q[76:],w,q[:76],o0)
    assert abs(e-rec['official']['error_2']*1000)<1.e-7
    state=states.save(log.path/'grid',tree=tree,x=x,w=w,o=o)
    savejson(log.path/'plans.json',meta)
    return dict(status='recovered',state=state,source=source,parent=meta['parent'],L=L,m=m,
        plan_sha256=digest(log.path/'plans.json'),followers=nf,provisional_one_body=True,
        e2_mHa=e,accepted=eng.accepted,candidate_sha256=rec['archive_sha256'])

def group(raw,native,log,name,*specs):
    from apex import Log
    from cold import flush
    outcomes={}
    with Checks(log) as reader:
        for spec in specs:
            source,steps,cycles=spec.split('X')
            stage='recover'+source
            child=Log(log.path.parent/stage)
            result=recover(raw,native,child,name,source,steps,cycles,reader)
            child('done',stage=True,**result)
            savejson(child.path/'report.json',result)
            outcomes[stage]=result['e2_mHa']
            flush()
    return dict(status='batch',outcomes=outcomes)


