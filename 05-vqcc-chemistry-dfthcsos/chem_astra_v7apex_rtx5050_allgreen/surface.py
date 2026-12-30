# SPDX-License-Identifier: Apache-2.0
"""Accept exact two-body Gram changes plus the one-body spectral tangent.
Verify the actual matched spectrum, error, and gap on every retained grid.
"""
from coupled import *
from cotrain import row_refine
from transition import derivatives
from grouped import bestblock
from physics import chart_gradient
from orientation import planted_shift,frame,canonical
from parallel_fit import rederive

def packet(q,loc,turns,u,w,tree,y,res,coef,E,pe,p1,alpha):
    # The two-body contributions are exact. Include every quadratic
    # cross term from the local spectral model in the one-body bill.
    n=len(loc)
    if not n:return q,0,0.,0.
    z=q.copy(); d=proj(decode(turns,tree))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    C[np.arange(n),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=res@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    dy=(d-(d@pe.T)@p1)*coef[loc,None]
    yy=dy@dy.T
    grad1=2*dy@pack(E)+yy.diagonal()
    active=np.ones(n,bool);tot1=tot2=0.
    base1=np.vdot(E,E)
    cut=.01954**2
    while np.any(active):
        r=ad.diagonal();f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*r*r+4*mu*r*norm+mu**2*norm**2
        # A change in one-body error costs little if its new value still
        # clears the target. Above the target, pay for the excess in full.
        before=base1+tot1
        total=f+.0015*grad1+.23*(np.maximum(0.,before+grad1-cut)-max(0.,before-cut))
        total[~active]=np.inf;j=total.argmin()
        if total[j]>=-1.e-16:break
        tot1+=grad1[j];tot2+=f[j];active[j]=False
        grad1+=2*yy[j]
        z[loc[j]]=turns[j]
        b=dd[j];s=ad[j].copy();t=ad[:,j].copy();cross=cc[:,j]
        lin+=aa[:,j]*b+t*(s+mu[j]*b)
        dr+=np.outer(s,b)+np.outer(b,s+mu[j]*b)
        lin+=cross*dr[j]
        aa+=np.outer(t,cross)+np.outer(cross,t+norm[j]*cross)
        ad+=np.outer(cross,b)
    return z,int((~active).sum()),float(tot1),float(tot2)

def evolve(eng,z,meta,count,cycle,law):
    raw=eng.raw;tree=eng.edges
    w=z['W'];o=z['H2_I']-w.sum(1)
    q=z['angle_words'];off=planted_shift(len(q))
    x=frame(q,tree,off)[0]^off
    T=np.array(meta['labels'][76:],'u2')
    rows=decode(q[:76],tree)
    coeff=(w@o[:,:,None]).ravel()
    expected=None
    for it in range(count):
        post=x[76:]^off[76:]
        u,y,e,g,h=derivatives(raw,post,w,tree)
        e2=np.vdot(e,e)*1.e6
        if expected is not None:assert abs(e2-expected)<1.e-5
        H=raw.base-unpack(o.ravel()@y)
        if it%6==0:
            x[:76],rows,_=row_refine(x[:76],H,tree,meta,rounds=5)
        E,ev,U,vals,perm=matched(H,rows)
        e1=np.vdot(E,E)*1.e6
        pe=proj(U.T[perm]);p1=proj(rows)
        adj=p1@pack(E)
        mat=E-unpack(adj@pe)
        # One-body pressure is reduced dynamically when the measured error
        # clears the target. For weak bands only, test larger packet moves.
        alpha=[.024,.007,.0008,.042,.08,.012,.002][it%7] if e1<19.56**2 else [.07,.12,.19,.05][it%4]
        if it>=count-2 and e1>=19.62**2:alpha=.09
        ga,amp=chart_gradient(post,tree,coeff[:,None]*(u@mat))
        G=g+alpha*ga/STEP
        hh=h+.5*alpha*(coeff[:,None]*amp)**2
        trial,gain,groups=chain.grouped(x[76:],G,hh,meta['chains'],T,
            safety=[1.007,.96,.91,1.,.98,.93,1.][it%7],split=it%3==2)
        loc,alt=bestblock(x[76:],trial,gain,groups,220)
        out,num,d1,d2=packet(post,loc,alt^off[76:][loc],u,w,tree,y,e,coeff,E,pe,p1,alpha)
        expected=e2+d2*1.e6
        chain.check(out,meta['plans'],76)
        if num:
            change=proj(decode(out[loc],tree))-proj(u[loc])
            nextH=H-unpack(coeff[loc]@change)
            exact=np.linalg.norm(matched(nextH,rows)[0])*1000
            if exact>max(19.72,np.sqrt(e1)+.03) and d2>=-1.e-6:
                out=post;num=0;expected=e2
        eng.log('packet',cycle=cycle,it=it,e1=np.sqrt(e1),e2_fit=np.sqrt(e2),predicted_e1=np.sqrt(max(0.,e1+d1*1.e6)),accepted=num,alpha=alpha)
        x[76:]=out^off[76:]
        del e,u,y
    q=canonical(x,tree,off)
    u=decode(q[76:],tree)
    y=y_of(u,w)
    wh,oh=gap_retract(raw,y,w,o)
    H=raw.base-unpack(o.ravel()@y)
    x[:76],rows,_=row_refine(x[:76],H,tree,meta,rounds=12)
    q[:76]=canonical(x[:76],tree,off[:76])
    chain.check(x,meta['plans'])
    state=dict(z,angle_words=q,U=u.reshape(*w.shape[:2],76),W=wh,H2_I=oh+wh.sum(1))
    return state

def run(raw,name,source,candidate,label,cycles=3,n=24):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    path=prev/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/info['source']/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    tie=layout(*state['W'].shape[:2])
    log=LogCPU(root/label)
    log('start',source=source,candidate=candidate,input_hash=digest(path))
    recs=[]
    def rank(r):
        a=r['official']
        return (not r['gate'],not admissible(r),1000*a['error_2']+max(0.,1000*a['error_1']-19.85)+30*max(0.,a['lambda_eff']-46.9348))
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        for i in range(cycles):
            state=evolve(eng,state,meta,n,i,[.16,.045,.30,.075][i%4])
            q,w=state['angle_words'],state['W']
            recs.append(reader.trial(eng,'pre'+str(i),q[76:],w,q[:76],state['H2_I']-w.sum(1)))
            rounds=[(.4,.01974,1.4e-6,4.e-6,320),(3.,.01964,1.7e-6,3.e-6,310)]
            children=Coupled(raw,state).optimize(eng,'c'+str(i)+'x',rounds)
            recs+=children
            state=read_candidate(eng,min(children,key=rank))
            if min(recs,key=rank)['gate']:break
        best=min(recs,key=rank)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    run(raw,*sys.argv[1:5],*map(int,sys.argv[5:]))
    assert 'torch' not in sys.modules
