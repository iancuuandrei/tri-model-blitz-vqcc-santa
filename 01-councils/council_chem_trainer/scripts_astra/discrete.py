"""Exact FP64 low-rank scores for a compensated candidate. Pair interactions allowed across disjoint group sets."""
from engine import *
def beam(T,u):
    # Two distinct intermediate overlaps. The two root paths are reconstructible by backpointers.
    nodes={i:u[:,i,None] for i in range(N)}; hist=[]
    for i,j in reversed(T.ed):
        x,y=nodes[i],nodes.pop(j)
        h=y.shape[1]; x,y=np.broadcast_arrays(x[:,:,None],y[:,None,:])
        a=np.floor(np.arctan2(y,x)/step)[...,None]+np.arange(2)
        score=(x[...,None]*np.cos(step*a)+y[...,None]*np.sin(step*a)).reshape(len(u),-1)
        p0=score.argmax(1);m=score.max(1,keepdims=True)
        a1=np.where(score<m-1.e-13,score,-np.inf)
        p1=np.where(np.isfinite(a1.max(1)),a1.argmax(1),p0)
        sel=np.stack([p0,p1],1)
        nodes[i]=np.take_along_axis(score,sel,1)
        hist.append((np.take_along_axis(a.reshape(len(u),-1),sel,1),sel//(2*h),sel//2%h))
    sel={0:np.broadcast_to([0,1],(len(u),2))};out=[]
    for (i,j),(w,p,q) in zip(T.ed,reversed(hist)):
        k=sel[i];out.append(np.take_along_axis(w,k,1))
        sel[i],sel[j]=np.take_along_axis(p,k,1),np.take_along_axis(q,k,1)
    return np.stack(out,2)*step
def search(T,a,w,seq,pair=True,check=False):
    # 20 IDs per packet, two adjacent moves at each of two selected coordinates + two beam proposals.
    u,ctx=T.decode(a);z,y,e=model(u,w);A=add(w@y)
    r=order[seq]//B;b=order[seq]%B
    gu=vjp(u,A@e); slope=T.pull(gu,ctx)*ctx[2]
    h=dots(A,A)*ctx[2]**2
    best=(step*step*h-step*np.abs(slope))[seq]
    best=np.where(abs(ctx[2][seq])<1e-10,np.inf,best)
    loc=best.argsort(1)[:,:2]
    zeta=project(gu[seq],u[seq])/(2*dots(A[seq],A[seq])+1.e-12)
    zeta/=np.maximum(1.,np.linalg.norm(zeta,axis=1,keepdims=True)/.18)
    cand=beam(T,u[seq]-1.4*zeta)
    edit=np.broadcast_to(a[seq,None],(len(seq),4,N-1)).copy()
    ed=np.stack([loc[:,0],loc[:,0],loc[:,1],loc[:,1]],1)
    edit[np.arange(len(seq))[:,None],np.arange(4),ed]+=np.array([-step,step,-step,step])
    cand=np.concatenate((cand,edit),1)
    L=cand.shape[1];new=T.decode(cand.reshape(-1,N-1))[0]
    dp=pack(new).reshape(len(seq),L,-1)-pack(u[seq])[:,None]
    inv=np.linalg.inv(z@tr(z)+.0001*np.eye(B))
    diff=[];response=[];ts=[];valid=np.ones((len(seq),L),bool)
    for k in range(2):
        ri=r[:,k];bi=b[:,k]
        Z=z[ri];coef=(dp@tr(Z))@inv[ri]
        den=1.+coef[np.arange(len(seq)),:,bi]
        valid&=den>.25
        d=(dp-coef@Z)/np.maximum(.25,den[:,:,None])
        v=w[ri,bi]
        H=(v[:,None]@y[ri])+.5*dots(v,v)[:,None]*d
        diff.append(d.reshape(-1,P));response.append(H.reshape(-1,P));ts.append(coef)
    dd=np.stack(diff,1);hh=np.stack(response,1)
    lin=4*np.einsum('ijk,ijk->i',dd@e,hh)
    cross=np.zeros((len(dd),len(dd)))
    for k,l in itertools.product(range(2),repeat=2):
        d=dd[:,k];v=hh[:,k];D2=dd[:,l];V2=hh[:,l]
        cross+=4*((d@D2.T)*(v@V2.T)+(d@V2.T)*(v@D2.T))
    gain=lin+.5*np.diag(cross)
    good=valid.ravel()&(np.sum(dd**2,axis=(1,2))>1.e-18)
    gain[~good]=np.inf
    idx=gain.argmin();chosen=[idx];val=gain[idx]
    if pair:
        legal=(r[:,None,:,None]!=r[None,:,None,:]).all((2,3))
        val2=np.where(legal.repeat(L,0).repeat(L,1),gain[:,None]+gain+cross,np.inf)
        if val2.min()<val:chosen=list(np.unravel_index(val2.argmin(),val2.shape));val=val2.min()
    if val>=-1.e-16 and not check:return a,w,(0,0,0.)
    a2=a.copy();w2=w.copy()
    for x in chosen:
        i,t=divmod(x,L);a2[seq[i]]=cand[i,t]
        for k in range(2):
            g=r[i,k];j=b[i,k];coef=ts[k][i,t]
            w2[g]-=np.outer(coef,w[g,j])/(1+coef[j])
    e2=model(T.decode(a2)[0],w2)[2]
    exact=dot(e2,e2)-dot(e,e);delta=abs(exact-val)
    assert delta<1e-10
    if exact>=-1.e-16:return a,w,(0,0,delta)
    return a2,w2,(len(chosen),int(np.any(gain[chosen]>0)),delta)
def polish(T,a,w,end,mode):
    a=step*np.rint(a/step)
    wc=sweep(T.decode(a)[0],w,2)
    if mode=='none':return a,wc,{}
    stats=np.zeros(4);tick=0;worst=0.;rng=np.random.default_rng(5507)
    while time.process_time()<end:
        if tick%6==0:seq=rng.permutation(D).reshape(-1,20)
        a,wc,(n,up,delta)=search(T,a,wc,seq[tick%6],pair=mode=='pair')
        worst=max(worst,delta);stats+=[1,n,int(n==2),up];tick+=1
        if tick%6==0:wc=sweep(T.decode(a)[0],wc)
    return a,wc,dict(packets=int(stats[0]),ids=int(stats[1]),pairs=int(stats[2]),uphill=int(stats[3]),max_defect=worst)
if __name__=='__main__':
    d=np.load(HERE/'vp42.npz');u=d['u'];w=d['w']
    T=Tree(u,w);a=T.encode(u);a=step*np.rint(a/step)
    print('start',err(T.decode(a)[0],w),flush=True)
    a,w,rec=polish(T,a,w,time.process_time()+1,'pair')
    print(err(T.decode(a)[0],w),rec,peak())
