# SPDX-License-Identifier: Apache-2.0
"""Periodic training on row-selectable code cosets. Based on #43 integrated.py."""
from integrated import *
from parity import combos
from local import local
from measure import evaluate
from finish import one,polish,offsets,edges,assignment,from_words
from hashlib import sha256
from functools import lru_cache

@lru_cache(None)
def alphabet(J,count):
    v=np.arange(1<<J)
    for u in combos(J,count):
        v=v[np.asarray([(int(x)&u).bit_count()%2==0 for x in v])]
    return ((v[:,None]>>np.arange(J))&1).astype(float)
def nearest(x,mass,J,count,start):
    p=x.copy().reshape(-1,75)
    a=mass.reshape(-1,75)
    C=alphabet(J,count)
    end=75//J*J
    m=slice(start*J,end)
    v=p[:,m].reshape(-1,J)
    z=a[:,m].reshape(-1,J)
    costs=(1.-4.*abs(.5*v-np.rint(.5*v)))*z**2
    word=C[(costs@C.T).argmin(axis=1)]
    p[:,m]=((np.rint((v-word)*.5)*2+word).reshape(len(p),-1))
    return np.rint(p).reshape(x.shape)
def check(q,J,count,start):
    v=q[...,start*J:(75//J)*J].reshape(-1,J)
    C=alphabet(J,count)
    assert np.all(np.any(np.all((v[:,None,:]&1)==C,axis=-1),axis=1))
class Code(Integrated):
    def __init__(self,M,shape,E,price,J,count,start):
        super().__init__(M,shape,E,price)
        self.origin=t.zeros_like(self.h)
        self.grid=t.full_like(self.h,64.)
        self.grid[...,start*J:(75//J)*J]=32.
    def value_grad(self,x):
        a,w=self.split(x)
        u,mass,co,si=self.forward_angles(a)
        z,y=self.forward(u,w)
        res=t.addmm(self.v,y.T,y,beta=-1.)
        err2=res.square().sum()
        g=(y@res).view(self.r,self.c,-1)
        Y=y.view_as(g)
        P=w@Y
        mu=P.square().sum(-1,True)
        phase=self.grid*(a-self.origin)
        factor=self.h*(phase.sin()/self.grid)**2
        risk=(factor*mass.square()).sum(-1,True)
        dP=(2*risk)*P
        dY=g+w.mT@dP
        dw=z@dY.mT+dP@Y.mT
        gz=w@dY
        gu=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        du=2*(gu@u.reshape(-1,n,1)).reshape_as(u)+2*u*(mu*factor@self.sub)
        val,gu,gw=self.regularizer(u,w,z,y)
        dtheta=self.backward_angles(du+gu,mass,co,si)+mu*mass.square()*self.h*(2*phase).sin()/self.grid
        return .25*err2+val+(mu*risk).sum(),asvec(dtheta,dw+gw),err2
def quantize(src,dst,J,nchecks,first,count,inner,price):
    M,A,G,D=reference();Dn=D/np.linalg.norm(D)
    U,W=loadvw(src)
    E=hub(U,W)
    F=Code(M+.0021*np.outer(Dn,Dn),W.shape,E,price,J,nchecks,first)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    fn=solver(F,x,hist=15,eps=.000105)
    x=fn(x,820)
    start=time.monotonic();rec=[]
    ramp=np.r_[np.geomspace(.94,.048,int(count*.53),endpoint=False),np.geomspace(.048,.0007,count-int(count*.53)),.00025,.0001,.00004]
    for k,tau in enumerate(ramp):
        a,w=F.split(x)
        _,_,mass,mu=F.stiffness(x)
        sen=mass*mu.sqrt()
        ratio=(sen/tau).clamp(max=15)
        h=(.008*ratio**8).clamp(min=1e-8,max=2.)
        if k>=count:h.fill_([2.,12.,72.][k-count])
        raw=cpu(a).astype(float)/unit
        q=nearest(raw,cpu(mass).astype(float),J,nchecks,first)
        F.origin.copy_(gpu((q%2)*unit))
        F.h.copy_(h);F.penalty_set(h,sen)
        x=fn(x,inner)
        if k%10==0 or k==count+2:
            block=adjust(x,F,M,A,G,D,E)
            a,w=F.split(x)
            val=float(F.value_grad(x)[2].sqrt()*1000)
            rec.append(dict(k=k,objective=val,joint=block,seconds=round(time.monotonic()-start,1)))
            print(dst,rec[-1],flush=True)
    a,w=F.split(x)
    q=nearest(cpu(a).astype(float)/unit,cpu(F.stiffness(x)[2]).astype(float),J,nchecks,first).astype(np.int64)%128
    check(q,J,nchecks,first)
    W=cpu(w).astype(float)
    grid_save(dst+'raw',q,W,E,M,steps=rec)
    W=refit(q,W,E,M+.0021*np.outer(Dn,Dn),2100,price)
    grid_save(dst,q,W,E,M,steps=rec)
def coded_one(src,J,ck,first):
    M,A,G,D=reference()
    q,W,E=load_grid(src);edges[:]=E
    U=decode_on(q,E);Y=makeY(U,W)
    check(q,J,ck,first)
    stride=np.ones(75,np.int64);stride[first*J:75//J*J]=2
    best=None;records=[]
    for price in (.08,.21,.03,.15,.32,.0):
        o0=signed_offsets(A,Y,D,W,price)
        H=A-unpack(o0@Y);d,V=np.linalg.eigh(H);a=encode_on(V.T,E)
        u=np.abs(V.T.copy());amp=np.empty_like(a)
        for k in reversed(range(75)):
            p,c=E[k];u[:,p]=np.hypot(u[:,p],u[:,c]);amp[:,k]=u[:,p]
        ow=nearest(a/unit,amp,J,ck,first).astype(np.int64)%128
        ow,e=polish(H,ow,7,steps=49,seed=192,stride=stride)
        trace=[float(e)];o=o0.copy()
        for k in range(32):
            if e<.01968:break
            _,o=offsets(A,Y,o,from_words(ow,7),o0,ridge=.0004 if k<5 else .00008)
            H=A-unpack(o@Y)
            ow,e=polish(H,ow,7,steps=13,seed=193+k,stride=stride)
            trace.append(float(e))
            if k>=11 and e>.022:break
        check(ow,J,ck,first)
        R,O,H=correct(W,o,A,Y,G);y=makeY(U,R)
        row=metrics(A-unpack(O.ravel()@y),G,R,O,from_words(ow,7),np.linalg.norm(y.T@y-M))
        row.update(tilt=price,shape=R.shape,J=J,checks=ck,start=first,one_trace=trace)
        records.append(row)
        print(src,price,e*1000,row['error_2']*1000,row['lambda_eff'],flush=True)
        key=(max(0.,row['error_1']-.01997),max(0.,row['error_2']-.01996),row['lambda_eff'])
        if best is None or key<best:
            best=key
            path=Path(src+'joint.npz')
            np.savez(path,U=U,W=R,H2_I=O+R.sum(1),tree_edges=E,angle_words=np.concatenate([ow,q.reshape(-1,75)]),brot=7,**ref.load_fixed_shifts())
            Path(src+'joint.json').write_text(json.dumps(dict(**row,sha256=sha256(path.read_bytes()).hexdigest(),trials=records),indent=2))
        if e<.01997 or (row['error_2']>.0205 and len(records)>=2):break
def train_code(job):
    src,tag,nc,first,deep=job.split(':')
    nc,first,deep=map(int,(nc,first,deep))
    init()
    if deep:
        local(src,tag+'extra',[(4400,1.3e-6,1.2e-9,3e-7),(5400,4e-7,1.5e-10,2e-8)])
        src=tag+'extra1';clear()
    quantize(src,tag,6,nc,first,90 if deep else 71,181 if deep else 148,4.0e-7)
    clear()
    coded_one(tag,6,nc,first)
if __name__=='__main__':
    for job in sys.argv[1:]:train_code(job)
