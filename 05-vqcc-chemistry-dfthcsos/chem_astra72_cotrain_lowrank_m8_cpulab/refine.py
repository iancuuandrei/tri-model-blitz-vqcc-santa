# SPDX-License-Identifier: Apache-2.0
"""Paired transition relocking and exact projected Gram updates."""
from real import *
def from_screen(tag):
    a=load('screen/'+str(tag)+'.npz')
    meta=json.loads(Path('screen/'+str(tag)+'.json').read_text())
    return a['q'],a['w'],a['o'],a['tree'],a['one'],meta
def store_screen(tag,z,w,o,t,one,meta):
    np.savez('screen/'+str(tag)+'.npz',q=z,w=w,o=o,tree=t,one=one)
    dump('screen/'+str(tag)+'.json',meta)
def target(p,start,n):
    if 'labels' in p:return np.asarray(p['labels'][start:start+n],'u2')
    return targets(np.arange(start,start+n),p['masks'])
def check(z,plans,start):
    assert np.all(z>>6==(z>>5)&1)
    for p in plans:assert np.array_equal(parity(z[:,p['idx']],np.asarray(p["P"])),target(p,start,len(z)))
def trial_groups(q,g,h,plans,safety=1.,start=76):
    # Candidate blocks are non-overlapping. Every proposal stays on its own code.
    x=signed(q);trial=q.copy()
    occupied=set();groups=[]
    for p in plans:
        a=p['idx'];occupied.update(a);groups.append(a)
        trial[:,a],_=solve(q[:,a],g[:,a],safety*h[:,a],np.asarray(p['P']),p['k'],target(p,start,len(q)),5,-1)
    a=np.array(sorted(set(range(q.shape[1]))-occupied),int)
    if len(a):
        d=np.rint(-g[:,a]/np.maximum(2*safety*h[:,a],1.e-23)).clip(-2,2).astype(int)
        trial[:,a]=((x[:,a]+d).clip(-32,31)%128).astype('u1')
        groups.extend([[j] for j in a])
    step=signed(trial)-x
    predicted=-step*(g+h*step)
    gain=np.stack([predicted[:,v].sum(1) for v in groups],axis=1)
    return trial,gain,groups
def bestblock(q,trial,gain,groups,limit=350):
    block=gain.argmax(1);value=gain.max(1);loc=np.flatnonzero(value>1e-18)
    loc=loc[np.argsort(-value[loc])[:limit]]
    alt=q[loc].copy()
    for j in np.unique(block[loc]):
        sel=np.flatnonzero(block[loc]==j); idx=groups[j]
        alt[sel[:,None],idx]=trial[loc[sel,None],idx]
    return loc,alt
def greedy(q,loc,turns,u,w,tree,y,res):
    # Exact per-row residual Gram interactions, one projector move per row per sweep.
    n=len(loc)
    if not n:return q,0,0.
    z=q.copy(); d=proj(decode(turns,tree))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    C[np.arange(n),loc//63]=w.reshape(-1,24)[loc]
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=res@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    active=np.ones(n,bool);total=0.
    while np.any(active):
        r=ad.diagonal();f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*r*r+4*mu*r*norm+mu**2*norm**2
        f[~active]=np.inf;j=f.argmin()
        if f[j]>=-1.e-16:break
        total+=f[j];active[j]=False
        z[loc[j]]=turns[j]
        b=dd[j];s=ad[j].copy();t=ad[:,j].copy();cross=cc[:,j]
        lin+=aa[:,j]*b+t*(s+mu[j]*b)
        dr+=np.outer(s,b)+np.outer(b,s+mu[j]*b)
        lin+=cross*dr[j]
        aa+=np.outer(t,cross)+np.outer(cross,t+norm[j]*cross)
        ad+=np.outer(cross,b)
    return z,int((~active).sum()),float(total)
def project_relax(q,w,tree,plans,rounds=22):
    den=np.load("density.npy")
    with np.errstate(all='raise',under='ignore'):
        tilt=2*(4.080728572423368-AIM)/np.vdot(den,den)**2
        last=None;total=0;tic=time.perf_counter()
        for it in range(rounds+1):
            u=decode(q,tree);y=y_of(u,w);e=y.T@y;e-=M
            e2=float(np.linalg.norm(e)*1000)
            for s in range(0,len(e),128):e[s:s+128]-=tilt*den[s:s+128,None]*den
            norm=np.vdot(e,e)*1e6
            if last is not None:assert abs(norm-last)<1e-7,(norm,last)
            if it%3==0 or it==rounds:print("sweep",it,"e2",e2,"tilted",np.sqrt(norm),"moves",total,"elapsed",round(time.perf_counter()-tic,2),stats()['peak_RSS_bytes'],flush=True)
            if it==rounds:break
            gy=(y@e).reshape(len(w),24,-1)
            grad=np.empty((len(q),N));mass=np.empty(len(q))
            for j in range(len(w)):
                sl=slice(63*j,63*j+63)
                a=w[j]@y[24*j:24*j+24];mass[sl]=(a*a).sum(1)
                grad[sl]=2*(unpack(w[j]@gy[j])@u[sl,:,None])[:,:,0]
            g,amp=chart_gradient(q,tree,grad)
            trial,gain,groups=trial_groups(q,g/STEP,mass[:,None]*amp**2,plans,1.012 if it<7 else 1.0001)
            loc,alt=bestblock(q,trial,gain,groups,235)
            q,count,diff=greedy(q,loc,alt,u,w,tree,y,e)
            del e,gy
            check(q,plans,76)
            if not count:break
            total+=count;last=norm+diff*1e6
            if abs(diff)<1.e-10:break
    return q,total
def one_repair(q,H,tree,plans,rounds=12):
    rows=decode(q,tree);er,ev,V,val,perm=matched(H,rows)
    err=np.vdot(er,er)
    for it in range(rounds):
        g,h=prices1(q,H,tree)
        trial,gain,groups=trial_groups(q,g,h,plans,1.005,0)
        loc,alt=bestblock(q,trial,gain,groups,76)
        if not len(loc):break
        v=decode(alt,tree);old=err
        for j,k in enumerate(loc):
            a=rows[k].copy();rows[k]=v[j]
            er=matched(H,rows)[0];f=np.vdot(er,er)
            if f<err-1.e-14:q[k]=alt[j];err=f
            else:rows[k]=a
        if err>=old-1.e-12:break
    check(q,plans,0)
    return q,rows,np.sqrt(err)*1e3
def recover(q,w,o,tree,plans,kappa=.08,share=.068):
    u=decode(q,tree);y=y_of(u,w)
    o0=soften(raw,y,o,kappa)
    wh,oh=gap_retract(raw,y,w,o0)
    yh=y_of(u,wh);H=raw.base-unpack(oh.ravel()@yh)
    print("recover",kappa,"retracted",loss(yh),"lambda",summary(raw,yh,wh,oh)[0]['lambda_eff'],flush=True)
    one=one_grid(H,tree,share=share,inner=50)
    one,_,orig=polish_one(H,one,tree,rounds=10)
    one=gauge(one,tree)[0]
    g,h=prices1(one,H,tree)
    mat=np.zeros((76,76))
    for p in plans:
        a=p['idx']
        mat+=solve(one[:,a],g[:,a],h[:,a],np.asarray(p['P']),p['k'])[:,target(p,0,76)]
    ot=assignment(mat,76)[1];one=one[ot]
    for p in plans:
        a=p['idx']
        one[:,a],_=solve(one[:,a],g[ot[:,None],a],h[ot[:,None],a],np.asarray(p['P']),p['k'],target(p,0,76))
    one,rows,e1=one_repair(one,H,tree,plans)
    if e1>19.65:oh=absorb_one(raw,yh,wh,oh,rows,cut=.01950)
    oh=active_offsets(raw,yh,wh,oh,rows,cut=.01962)
    wf,of=gap_retract(raw,yh,wh,oh)
    wf,of=rotate(wf,of,iters=100)
    s=energy(u,wf,of,one,tree)
    print("final",kappa,"initial e1",1000*orig,"repair",e1,s,stats(),flush=True)
    check(np.vstack((one,q)),plans,0)
    return wf,of,one,ot,s
def run(tag,rounds):
    q,w,o,t,one,meta=from_screen(tag);plans=meta['plans']
    print("start",tag,flush=True)
    q,n=project_relax(q,w,t,plans,rounds)
    meta['n_edits']=n
    for kappa in [.078,.103,.057,.14]:
        wf,of,one,ot,s=recover(q,w,o,t,plans,kappa)
        meta.update(kappa=kappa,order1=ot,final=s)
        store_screen(str(tag)+'r'+str(round(kappa*1000)),q,wf,of,t,one,meta)
        if s['e2_mHa']>20.3 or (s['e1_mHa']<19.97 and s['lambda_eff']<46.935):break
if __name__=="__main__":
    for tag in sys.argv[1:]:run(tag,25)