# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Exact incremental acceptance on the gap-retracted manifold.
Maintain all single-row Gram interactions, reread the actual one-body assignment
and account for the low-rank effect of offset rescaling before every acceptance.
"""
from joint96 import *
from scale96 import promote
from physics import AIM,unit
def step(x,q,w,o,spec,alpha,cut,weight,j,limit=260):
    u,y,res,g,h=derivatives(x,q[76:],w,x.e)
    rows=decode(q[:76],x.e);H=x.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(H,rows)
    adj=np.empty_like(ev);adj[perm]=proj(rows)@pack(e)
    z=(w@o[:,:,None]).reshape(-1)
    res+=x.target-x.M
    direction=unit(o)
    V=(direction[:,None,:]@y.reshape(*o.shape,-1))[:,0,:]
    S=V@V.T
    base=np.vdot(res,res)
    cross=np.vdot(V,V@res)
    covnorm=np.vdot(S,S)
    half=.5*np.vdot(o,o)
    rem=AIM-x.g0-abs(ev).sum()+ev.sum()
    assert abs(rem-half)<1.e-8 and rem>0
    add1=alpha*(e-(U*adj)@U.T)
    add2=-(cross/rem)*(U*(np.sign(ev)-1.))@U.T
    extra=z[:,None]*(u@(add1+add2))
    ddx=(x.target-x.M)
    grad=(w@(y@ddx).reshape(*o.shape,-1)).reshape(len(u),-1)
    extra+=2*(unpack(grad)@u[:,:,None])[:,:,0]
    del grad
    add,amp=chart_gradient(q[76:],x.e,extra)
    g+=add/STEP;h+=.5*alpha*(amp*z[:,None])**2
    trial,gain,groups=proposal(q[76:],g,h,spec,76,[1.002,.95,.82,1.005,.9][j%5],j%4==2)
    loc,alt=bestblock(q[76:],trial,gain,groups,limit)
    n=len(loc)
    if not n:return w,o,0
    d=proj(decode(alt,x.e))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    batch=loc//w.shape[1];coeff=w.reshape(-1,w.shape[2])[loc]
    C[np.arange(n),batch]=coeff
    b=(direction[batch]*coeff).sum(1)
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=res@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    t=d@V.T;v=a@V.T;r=rd.T@V.T
    one=np.linalg.norm(e);two=np.sqrt(base)
    before=(one,two)
    active=np.ones(n,bool)
    changed=0
    while active.any():
        b0=ad.diagonal()
        f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*b0*b0+4*mu*b0*norm+mu**2*norm**2
        f[~active]=np.inf
        i=f.argmin();active[i]=False
        idx=batch[i];beta=b[i];p=loc[i]
        hh=H-z[p]*unpack(d[i])
        er,ev1,_,_,_=matched(hh,rows)
        e1=np.linalg.norm(er)
        rem=AIM-x.g0-abs(ev1).sum()+ev1.sum()
        if rem<=0:continue
        tilt=half/rem-1
        sp=S.copy();sp[idx]+=beta*t[i];sp[:,idx]+=beta*t[i];sp[idx,idx]+=beta*beta*norm[i]
        vp=v[i].copy();tp=t[i].copy()
        vp[idx]+=beta*ad[i,i];tp[idx]+=beta*norm[i]
        new_cross=cross+2*beta*r[i,idx]+beta**2*dr[i,i]+2*vp@tp+mu[i]*(tp@tp)
        val=base+f[i]+2*tilt*new_cross+tilt**2*np.vdot(sp,sp)
        if val+weight*max(0.,e1-cut)**2>=two**2+weight*max(0.,one-cut)**2-1.e-17:continue
        changed+=1
        H=hh;one=e1;two=np.sqrt(val)
        base+=f[i];cross=new_cross;S=sp;q[p+76]=alt[i]
        a1=dd[i];a2=ad[i].copy();a3=ad[:,i].copy();k=cc[:,i]
        r[:,idx]+=beta*dr[:,i]
        r+=np.outer(a3,tp)+np.outer(a1,vp+mu[i]*tp)
        v[:,idx]+=beta*a3
        v+=np.outer(k,tp)
        t[:,idx]+=beta*a1
        lin+=aa[:,i]*a1+a3*(a2+mu[i]*a1)
        dr+=np.outer(a2,a1)+np.outer(a1,a2+mu[i]*a1)
        lin+=k*dr[i]
        aa+=np.outer(a3,k)+np.outer(k,a3+norm[i]*k)
        ad+=np.outer(k,a1)
    verify_partition(q,spec)
    y1=y_of(decode(q[76:],x.e),w)
    w,o=gap_retract(x,y1,w,o)
    y2=y_of(decode(q[76:],x.e),w)
    check1=np.linalg.norm(matched(x.base-unpack(o.ravel()@y2),rows)[0])
    check2=np.linalg.norm(y2.T@y2-x.M)
    err=max(abs(one-check1),abs(two-check2))
    assert err<1.e-9,(one,check1,two,check2)
    info('exact98',j,changed,1000*one,1000*two,err,1000*before[0],1000*before[1])
    return w,o,changed
def run(path,tag,cycles):
    checkenv()
    p=Path(path).resolve()
    assert p.is_relative_to(HERE)
    original=json.loads(p.with_suffix('.cpu.json').read_text())
    assert digest(p)==original['sha256']
    cfg=json.loads((p.parent/'config.json').read_text())
    folder=HERE/'extensions'/tag;folder.mkdir(parents=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    spec=cfg['chains']
    derive(q,spec)
    cfg.update(origin_exact=p.relative_to(HERE).as_posix(),input_exact=digest(p),cycles98=cycles)
    savejson(folder/'config.json',cfg)
    records={};best=original
    def write(label):
        nonlocal best
        r=save_result(raw,folder,label,q,w,o,records,inp)
        if select_key(r)<select_key(best):best=r
        return r
    for i in range(cycles):
        w,o=gap_retract(raw,y_of(decode(q[76:],raw.e),w),w,o)
        for j in range(10):
            a=[.012,.003,.001,.025,.004,.002,.001,.017,.007,.0008][j]
            w,o,n=step(raw,q,w,o,spec,a,.019905,9+j%3*3,j)
            if j in (3,7):
                q,err=sweep(raw,spec,q,w,o,i)
            if j in (3,7,9) and write('row%d_%d'%(i,j))['passes']:break
        if best['passes']:break
        q,w,o=loadq(HERE/best['path'])
        q,err=sweep(raw,spec,q,w,o,i)
        w,o,st=continuation(raw,q,w,o,14.,[1.2e-7,1.e-8,5.e-8,4.e-7][i%4],.01988,n=245)
        q,_=sweep(raw,spec,q,w,o,i)
        if write('step'+str(i))['passes']:break
        if best['official']['error_2']>.022 and i>0:break
        q,w,o=loadq(HERE/best['path'])
    savejson(folder/'best.json',best)
    print(tag,best['passes'],best['official'],flush=True)
    if best['passes']:promote(HERE/best['path'],HERE/'arms'/tag)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
