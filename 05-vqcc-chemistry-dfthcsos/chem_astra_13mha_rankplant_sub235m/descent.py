# SPDX-License-Identifier: Apache-2.0
"""Coupled integer steps preserving every planted adjacent delta check."""
from joint import *
OFF=np.array([0,-1,1,-2,2])
def proposals(z,grad,diag,levels):
    # Treat a lane as a length-15 Markov chain. The state is the integer
    # displacement in [-2,2]. An edge is legal iff every constrained bit
    # receives an identical XOR on both sides.
    z=((z+64)%128-64).reshape(-1,15,5)
    n=len(z)
    energy=(grad[:,:,None]*OFF+diag[:,:,None]*np.square(OFF)).reshape(n,15,5,5)
    row=np.arange(n)[:,None]
    col=np.arange(5)
    dp=np.zeros((n,5,5));dp[:,:,1:]=np.inf
    prev=np.zeros((n,5,5),int)
    back=[]
    for k in range(15):
        w=z[:,k,:,None]+OFF
        delta=w^z[:,k,:,None]
        mask=(1<<levels[k])-1
        allowed=((prev[:,:,:,None]^delta[:,:,None,:])&mask[None,:,None,None])==0
        cand=np.where(allowed,dp[:,:,:,None],np.inf)
        ix=cand.argmin(2)
        dp=cand.min(2)+np.where((w>=-32)&(w<=31),energy[:,k],np.inf)
        back.append(ix)
        prev=delta
    cost=dp.min(2)
    s=dp.argmin(2)
    moves=np.zeros_like(z)
    for k in range(14,-1,-1):
        moves[:,k]=OFF[s]
        s=back[k][row,col,s]
    assert np.all(s==0)
    return moves.reshape(-1,75),cost

def run(tag,source,mode,out):
    t.backends.cuda.matmul.allow_tf32=False
    v,a,g0=load()
    with np.load(Path(tag)/'submission.npz') as data:
        z=data['angle_words'].copy()
        w=data['W']
        o=data['H2_I']-w.sum(1)
    if mode=='linked':
        with np.load(source) as seed:
            orig=seed['W']
            anchor=(seed['H2_I']-orig.sum(1)).ravel()@makeY(seed['V'],orig)
        level=np.asarray(json.loads(Path(tag+'.json').read_text())['levels'])
    else:
        with np.load(Path(source+'_uncoded')/'submission.npz') as seed:
            orig=seed['W']
            anchor=(seed['H2_I']-orig.sum(1)).ravel()@makeY(seed['U'],orig)
        level=np.asarray(next(m['levels'] for m in json.loads(Path(source+'.json').read_text())['tests'] if m['name']==tag))
    F=Anchored(v,w.shape,7)
    F.bounded=False
    F.install(o,anchor,.00012,0.)
    r,b,c=w.shape
    gw=gpu(w)
    step=np.pi/64
    def loss(q):
        theta=gpu(((q+64)%128-64).reshape(r,b,75))*step
        val,g,e=F.value_grad(asvec(theta,gw))
        return float(val),float(e.sqrt()),F.split(g)[0],theta
    records=[]
    initial=mixed_rank(z)
    z0=z.copy()
    for iteration in range(18):
        val,err,grad,theta=loss(z[76:])
        u,mass,_,_=F.forward_angles(theta)
        _,x=F.forward(u,gw)
        y=gw@x.reshape(r,c,-1)
        coeff=y.square().sum(-1,True)+.00012*(gw@gpu(o)[:,:,None]).square()
        diag=mass.square()*coeff*step**2
        scale=[1.0,.75,.50,1.30][iteration%4]
        moves,cost=proposals(z[76:],cpu(grad).reshape(-1,75)*step,cpu(diag).reshape(-1,75)*scale,level)
        order=cost.sum(1).argsort()
        count=int((cost.sum(1)<-1.e-13).sum())
        while count:
            q=z[76:].copy()
            ids=order[:count]
            q[ids]=(q[ids]+moves[ids])%128
            new,err2,_,_=loss(q)
            if new<val-1.e-10:
                z[76:]=q
                break
            count//=2
        if not count:
            if iteration>=4:break
            continue
        changes=moves[order[:count]]
        delta=z0.reshape(-1,15,5)^z.reshape(-1,15,5)
        delta[:,1:]^=delta[:,:-1].copy()
        assert not np.any(delta&((1<<level)-1))
        rec=dict(iteration=iteration,rows=count,step1=int((abs(changes)==1).sum()),step2=int((abs(changes)==2).sum()),
                 multiword_rows=int(((changes!=0).sum(1)>1).sum()),before_mHa=1000*err,after_mHa=1000*err2)
        print(rec,flush=True)
        records.append(rec)
    assert sum(mixed_rank(z))<=450-level.sum()
    wp,op,met=refit(v,a,g0,z,w,anchor,it=700,price=1.e-6)
    save_submission(out,z,7,wp,op)
    met.update(sweeps=records,before=initial,rank=mixed_rank(z),sum_r=sum(mixed_rank(z)),levels=level.tolist())
    Path(out+'.json').write_text(json.dumps(met,indent=2)+'\n')
    print(out,met['calibrated'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
