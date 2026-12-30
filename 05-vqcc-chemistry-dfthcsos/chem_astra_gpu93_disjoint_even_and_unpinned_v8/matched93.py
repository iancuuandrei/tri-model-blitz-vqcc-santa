# SPDX-License-Identifier: Apache-2.0
"""Modified for #93 equal-wave controls. From the converged continuous factors through hard-mask training and prefix recovery."""
from device92 import *
from apex import STEP,dm,words,angles,tensor,json,unit
from codes92 import bank,project85
def closechart(u,e,q):
    # Back-propagate integral half-turns. Choose the exact equivalent chart closest
    # to the reference words. Only the global sign of a projector can change.
    theta=angles(u,e)/STEP
    state=np.zeros((len(u),76),'i1')
    for k in reversed(range(75)):
        a,b=e[k]
        v=theta[:,k]*(1-2*(state[:,a]^state[:,b]))
        mul=np.rint((q[:,k]-v)/64).astype(int)
        theta[:,k]=v+64*mul
        state[:,a]^=(mul&1).astype('i1')
    assert np.max(abs(dm.reconstruct_u_vectors(theta/64,e)-(1-2*state[:,:1])*u))<1e-10
    return theta*STEP
def packed_loss(u,w,M):
    y=tensor(u,w,np.arange(len(u)).reshape(w.shape[:2]))
    return float(1000*np.linalg.norm(y.T@y-M))
def adjust(eng,th,w,q,meta):
    # Straight-through hard bits. The forward pass is the literal legal suffix.
    # Price discrete edits by the continuous angular adjoint (identity backward)
    # and keep only decreases of the full FP64 anchored physical objective.
    head=70-5*meta['depth']
    sl=slice(head,None)
    shape=(len(q),meta['depth']+1,5)
    eng.free.fill_(True)
    eng.trial.copy_(eng.x)
    _,g,d=eng.eval()
    grad=cpu(eng.split(g)[0])[:,sl]*STEP
    h=np.maximum(1.e-20,2*cpu(d)[:,sl]*STEP**2)
    src=q[:,sl].reshape(shape)
    target=bank.signed(src).astype(float)
    target[76:]=np.clip(target[76:]-(grad/h).reshape(-1,shape[1],5).clip(-4,4),-32,31)
    cost=np.zeros(shape)
    cost[76:]=h.reshape(-1,shape[1],5)
    cost[:76]=1.e-3
    if meta['kind']=='plant':
        P=np.asarray(meta['code']['P'],'u1')
        trial=project85(src,cost,P,True,initial=src,target=target,trials=2,seed=192)
    else:
        # Enumerate 64 common XORs per lane. All transition masks are invariant.
        xor=np.arange(64,dtype=np.uint8)
        prices=sum(cost[:,k,:,None]*(bank.signed(src[:,k,:,None]^xor)-target[:,k,:,None])**2 for k in range(shape[1]))
        trial=bank.physical(src^prices.argmin(-1).astype('u1')[:,None],src)
    if 'paired_with' in meta and not np.array_equal(trial[:,-1]^trial[:,-2],src[:,-1]^src[:,-2]):return th,0,0.
    trial=trial.reshape(len(q),-1)
    assert np.array_equal(trial[:76],q[:76,sl])
    movement=bank.signed(trial[76:])-bank.signed(q[76:,sl])
    gain=-np.sum(grad*movement+.5*h*movement**2,axis=1)
    start=eng.full(eng.x)[0]
    for cut in (1.,.4,.15):
        if meta['kind']=='plant':
            use=np.ones(len(th),bool)
        else:
            ids=np.argsort(-gain)[:max(1,int(sum(gain>0)*cut))]
            use=np.zeros(len(th),bool);use[ids]=True
        a=th.copy();a[use,sl]+=movement[use]*STEP
        value=eng.full(eng.join(gpu(a),gpu(w)))[0]
        if value<start:
            q[76:][use,sl]=trial[76:][use]
            return a,int(np.count_nonzero(movement[use])),start-value
        if meta['kind']=='plant':break
    return th,0,0.
def run(log,raw,native,trial,keep):
    folder=HERE/'prep'/trial
    meta=json.loads((folder/'meta.json').read_text())
    assert digest(folder/'seed.npz')==meta['seed_sha256']
    z=dict(np.load(folder/'seed.npz'))
    u,w,e,q=z['u'],z['w'],z['e'],z['q'].copy()
    r,b,c=w.shape
    apex.B=b
    ix=np.arange(r*b).reshape(r,b)
    eng=Engine(raw,ix,e,c,native,log)
    eng.replay_radius2=.0016
    head=70-5*meta['depth']
    warm=packed_loss(u,w,raw.M)
    log('warm',stage=True,continuous=meta['continuous_sha256'],e2=warm,seed=meta['seed_sha256'],head=head)
    a=closechart(u,e,z['baseq'][76:])
    mask=np.zeros(a.shape,bool)
    a,w,k=eng.solve(a,w,24,'continuous',locked=mask,check=True)
    mask[:,head:]=True
    a[:,head:]=q[76:,head:]*STEP
    a,w,k=eng.solve(a,w,180,'coupled',locked=mask)
    relaxed=eng.full(eng.x)[1]
    log('relax',stage=True,loss=relaxed,accepted=eng.accepted)
    # Use the known quantized solution as a proximal guide on stiff prefix
    # coordinates. The remaining prefix is co-trained and progressively re-locked.
    h=z['H'][76:,:head]
    guide=q[76:].astype(float)*STEP
    order=np.argsort(-h.ravel(),kind='stable')
    prefix=np.zeros_like(h,bool)
    prefix.ravel()[order[:int(keep*h.size)]]=True
    mask[:,:head]=prefix
    a[mask]=guide[mask]
    if keep:
        # Damped transport of the known grid solution. Retain the warm displacement.
        w=z['guide']+.055*(w-z['guide'])
        a[~mask]=guide[~mask]+.16*(a[~mask]-guide[~mask])
    timed=clock()
    a,w,k=eng.solve(a,w,160,'guide',locked=mask)
    t.cuda.synchronize()
    speed=(clock()-timed)/max(k,1)
    a,n1,g1=adjust(eng,a,w,q,meta)
    log('ste',stage=True,step=eng.accepted,changes=n1,objective_gain=g1,s_per_step=speed)
    waves=12  # #93 matched schedule, independent of pin fraction
    for j in range(waves):
        frac=(j+1)/waves
        count=round(h.size*(keep+(1-keep)*frac**2.5))
        prefix.ravel()[order[:count]]=True
        mask[:,:head]=prefix
        a[mask]=np.rint(a[mask]/STEP)*STEP
        a,w,k=eng.solve(a,w,22 if j<waves-1 else 140,'harden',locked=mask)
        if j==waves//2:
            a,n2,g2=adjust(eng,a,w,q,meta)
            log('ste',stage=True,step=eng.accepted,changes=n2,objective_gain=g2)
    assert mask.all() and np.array_equal(words(a[:,head:]),q[76:,head:])
    q[76:]=words(a)
    err=packed_loss(apex.decode(q[76:],e),w,raw.M)
    log('closed',stage=True,e2=err,steps=eng.accepted)
    np.savez(log.path/'grid.npz',q=q,e=e,w=w,o=z['go'])
    return dict(name=trial,keep=keep,warm_mHa=warm,coupled_tilted_mHa=relaxed,closed_mHa=err,
        accepted=eng.accepted,evals=eng.calls,max_drift=eng.drift,grid_sha256=digest(log.path/'grid.npz'))
if __name__=='__main__':
    name=sys.argv[1]
    job(name,run,name,float(sys.argv[2]) if len(sys.argv)>2 else .91)



