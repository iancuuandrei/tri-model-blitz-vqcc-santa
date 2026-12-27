# SPDX-License-Identifier: Apache-2.0
"""Plant codes before freezing. Use the same chart to run resolution controls."""
from experiment import *
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

def continuous(tag,v,a,g0,u,w):
    y=makeY(u,w)
    report=[]
    o=None
    for price in [.007,.09,.26,.65]:
        o=identity(a,g0,y,w,iters=110,c=price,init=o)
        wp,op,sc=calibrate(a,g0,v,y,w,o)
        yp=makeY(u,wp)
        met=measure(a,g0,yp,wp,op,e2=np.linalg.norm(yp.T@yp-v))
        met.update(price=price,scale_change=sc,anchor_drift=float(np.linalg.norm(o.ravel()@y-op.ravel()@yp)))
        print('continuous',tag,met,flush=True)
        report.append(met)
        np.savez(tag+'_lambda_'+str(price)+'.npz',V=u,W=wp,H2_I=op+wp.sum(1),err2=met['e2_mHa']/1000)
        Path(tag+'_lambda.json').write_text(json.dumps(report,indent=2)+'\n')
        if met['lambda_eff']<46.9 and met['e2_mHa']<19.95:break
    idx=min(range(len(report)),key=lambda k:(report[k]['e2_mHa']>19.95,report[k]['lambda_eff']))
    z=np.load(tag+'_lambda_'+str(report[idx]['price'])+'.npz')
    return z['W'],z['H2_I']-z['W'].sum(1)

def allowed(m):
    return m['e1_mHa']<19.95 and m['e2_mHa']<19.95 and m['gap_in_domain'] and m['gap_floor_pass'] and m['Lambda']>49.

def resources(w,b):
    f=SpinFreeData_V1(*w.shape,76,10,b)
    outer,inner=f.outer_state_prep_qubit_cost(),f.inner_state_prep_qubit_cost()
    Q=outer['persistent']+inner['persistent']+5*b+max(outer['temporary'],inner['temporary'],128-11-5*b)
    T=f.outer_state_prep()+f.inner_state_prep()+f.givens_rotations()
    return int(Q),int(T)

def control(tag,v,a,g0,u,w,b):
    # This comparison is from the identical continuous seed.
    uq,wq=round_fit(v,u,w,b,130)
    wp,op,anchor,row,d,met=fitted(v,a,g0,uq,wq,b,polish_iters=24)
    z=np.rint(signed(np.vstack([row,uq.reshape(-1,76)]),b)).astype(int)%(1<<b)
    q=from_words(z,b)
    assert np.max(abs(abs(np.sum(q*np.vstack([row,uq.reshape(-1,76)]),1))-1))<2.e-12
    y=makeY(q[76:].reshape(u.shape),wp)
    met=measure(a,g0,y,wp,op,q[:76],np.linalg.norm(y.T@y-v))
    Q,T=resources(wp,b)
    met.update(brot=b,shape=list(wp.shape),Q=Q,T_heur=T,rank=mixed_rank(z,b),pass_numeric=allowed(met))
    print(tag,met,flush=True)
    save_submission(tag,z,b,wp,op)
    Path(tag+'.json').write_text(json.dumps(met,indent=2)+'\n')
    return met

class Anchored(Angles):
    def forward_angles(self,a):
        # A continuous angle drifting through a signed chart boundary near
        # the last freeze can otherwise cause a discontinuous rotation.
        if self.bounded:
            a=t.clamp(a,-32*self.step,31*self.step)
        return super().forward_angles(a)

    def value_grad(self,x):
        val,g,err=super().value_grad(x)
        if self.bounded:
            a,_=self.split(x)
            ga,gw=self.split(g)
            blocked=((a<=-32*self.step)&(ga>0)) | ((a>=31*self.step)&(ga<0))
            g=asvec(t.where(blocked,0.,ga),gw)
        return val,g,err

    def install(self,o,anchor,mu,price):
        reg=price_fn(price)
        ot=gpu(o)
        target=gpu(anchor)
        def fn(u,w,z,y):
            c,_,dw=reg(u,w,z,y)
            d=ot.flatten()@y-target
            g=mu*ot[:,:,None]*d
            dw=dw+z@g.mT
            gu=t.index_select((w@g)/self.fac,-1,self.ix).reshape(-1,76,76)
            du=2*(gu@u.reshape(-1,76,1)).reshape_as(u)
            return c+.5*mu*(d@d),du,dw
        self.reg=fn

    def freeze_coset(self,x,frac):
        a,w=self.split(x)
        u,mass,_,_=self.forward_angles(a)
        _,y=self.forward(u,w)
        r,b,c=self.r,self.b,self.c
        gram=(y@y.T).reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        scale=(w@gram*w).sum(-1,True).clamp(min=1.e-10).sqrt()
        m=self.mod
        step=self.step
        projected=t.minimum(t.maximum(t.round((a/step-self.res)/m)*m+self.res,self.lower),self.upper)
        dist=(a/step-projected).abs()
        priority=mass.abs()*scale*m/(.15+dist)**1.35
        priority=t.where(self.mask==0,1.e9,priority)
        ids=t.topk(priority.flatten(),round(frac*a.numel()),sorted=False).indices
        self.mask.view(-1)[ids]=0
        a.copy_(t.where(self.mask==0,projected*step,a))

def coset(tag,v,a,g0,u,w,o,mode):
    y=makeY(u,w)
    anchor=o.ravel()@y
    h=a-unpack(anchor)
    ev,U=np.linalg.eigh(h)
    init=np.rint(signed(U.T)).astype(int)%128
    ow,_=polish(h,init,7,steps=28)
    rows=from_words(ow,7)
    aa,bb=linear_sum_assignment(-np.abs(rows@U))
    th=signed(np.vstack([rows,u.reshape(-1,76)]))
    wt=node_cost(th,stiffness(w,o,u,ev[bb],anchor_weight=.0001))
    if mode==-1:
        z=np.rint(th).astype(int)%128
        level=np.zeros((15,5),int)
    else:z,level=plant(th,wt,COUNTS[mode])
    F=Anchored(v,w.shape,7)
    F.bounded=mode!=-1
    r,b,c=w.shape
    x=asvec(gpu(th[76:].reshape(r,b,75))*F.step if F.bounded else gpu(encode(u)),gpu(w))
    chart=float((((Angles.forward_angles(F,F.split(x)[0])[0]*gpu(u)).sum(-1)).abs()-1).abs().max())
    assert chart<2.e-6,chart
    # A delta constraint at k involves both k and k-1. Retain the
    # union of the incident residue constraints at each endpoint.
    incident=level.copy()
    incident[:-1]=np.maximum(level[:-1],level[1:])
    F.mod=gpu((1<<incident).reshape(1,1,75))
    F.res=gpu(z[76:].reshape(r,b,75))%F.mod
    F.lower=-32+F.res
    F.upper=31-(31-F.res)%F.mod
    F.install(o,anchor,.0002,2.e-6)
    print(tag,'starting mask levels',level.tolist(),flush=True)
    schedule=np.r_[np.geomspace(.00025,.03,14),np.linspace(.045,.21,10),np.linspace(.24,.60,8),np.linspace(.68,1,5)]
    for k,p in enumerate(schedule):
        if F.bounded:
            F.split(x)[0].clamp_(-32*F.step,31*F.step)
            F.freeze_coset(x,float(p))
        else:
            F.freeze(x,float(p))
        it=205 if p<.30 else 150 if p<1. else 440
        x=train(F,x,steps=it,hist=10,update=it,eps=.0005,report=it)
        if k in [12,22,31]:
            ax,wx=F.split(x)
            ux=cpu(F.forward_angles(ax)[0]).astype(float)
            ww=cpu(wx).astype(float)
            y=makeY(ux,ww)
            o=identity(a,g0,y,ww,anchor,.1,iters=50,init=o)
            F.install(o,anchor,.00035,2.e-6)
    ax,wx=F.split(x)
    z[76:]=words(cpu(ax).astype(float),7).reshape(-1,75)
    if not F.bounded:
        z[76:]=np.rint(signed(from_words(z[76:],7))).astype(int)%128
    else:
        assert np.all((z[76:] % (1<<incident.ravel()))==cpu(F.res).reshape(-1,75))
        assert np.all((z>>6)==((z>>5)&1))
    rank=mixed_rank(z)
    if mode!=-1:assert sum(rank)<=450-sum(COUNTS[mode])
    w=cpu(wx).astype(float)
    wp,op,met=refit(v,a,g0,z,w,anchor,it=475,price=1.5e-6)
    met.update(name=tag,rank=rank,sum_r=sum(rank),levels=level.tolist(),pass_numeric=allowed(met['calibrated']))
    print(tag,met,flush=True)
    save_submission(tag,z,7,wp,op)
    Path(tag+'.json').write_text(json.dumps(met,indent=2)+'\n')
    return met

def run(path,tag,actions):
    t.backends.cuda.matmul.allow_tf32=False
    print('GPU',t.__version__,t.cuda.get_device_name(),flush=True)
    v,a,g0=load()
    z=np.load(path)
    u,w=z['V'],z['W']
    u=u/np.linalg.norm(u,axis=2,keepdims=True)
    w,o=continuous(tag,v,a,g0,u,w)
    for act in actions:
        if act.startswith('b'):
            control(tag+'_'+act,v,a,g0,u,w,int(act[1:]))
        else:
            coset(tag+'_'+act,v,a,g0,u,w,o,int(act))
        t.cuda.empty_cache()

if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
