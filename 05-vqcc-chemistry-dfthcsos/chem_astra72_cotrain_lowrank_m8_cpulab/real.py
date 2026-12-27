# SPDX-License-Identifier: Apache-2.0
"""Astra 72 B63 projection and one-body recovery. All physical output tables go through official lab.evaluate."""
from cpu60 import *
from codes import *
from types import SimpleNamespace
import time, itertools
M=np.load('M76.npy',mmap_mode='r')
_,_,beta=fixed()
with open(ref.PACKAGED_FCIDUMP,'rb') as f:
    f.seek(-256,2); core=float(f.read().splitlines()[-1].split()[0])
raw=SimpleNamespace(base=np.load('A76.npy'),g0=ref.UPPER_ENERGY-core+113*beta)
def y_of(u,w):
    n=len(w)
    return (w.transpose(0,2,1)@proj(u).reshape(n,w.shape[1],-1)).reshape(-1,D)
def loss(y):
    return float(np.linalg.norm(y.T@y-M)*1000)
def prices(q,w,edges,tilt=False):
    u=decode(q,edges); y=y_of(u,w)
    e=y.T@y-M
    e2=float(np.linalg.norm(e)*1000)
    if tilt:
        den=np.load("density.npy")
        e-=(2*(4.080728572423368-AIM)/np.vdot(den,den)**2)*np.outer(den,den)
    grad=np.empty((len(q),N));mass=np.empty(len(q))
    for j in range(len(w)):
        sl=slice(63*j,63*j+63)
        a=w[j]@y[24*j:24*j+24];mass[sl]=(a*a).sum(1)
        grad[sl]=2*(unpack(a@e)@u[sl,:,None])[:,:,0]
    g,amp=chart_gradient(q,edges,grad)
    return g/STEP,mass[:,None]*amp**2,e2
def prices1(q,H,edges):
    rows=decode(q,edges);err,_,_,vals,_=matched(H,rows)
    g,amp=chart_gradient(q,edges,vals[:,None]*(rows@err))
    return g/STEP,.5*(amp*vals[:,None])**2
def assign1(q,H,edges,plans):
    g,h=prices1(q,H,edges)
    P=[];tags=[]
    for p in plans:
        a=p['idx']
        P.append(dict(cost=solve(q[:,a],g[:,a],h[:,a],np.asarray(p['P']),p['k'])))
        tags.append(targets(np.arange(76),p['masks']))
    bill,order=match(P,0,76,76,tags)
    return encode_words(q,g,h,plans,0,order)[0],order
def start(src,order=None):
    z=load(files[src])
    q=z['angle_words'];w=z['W'];tree=z['tree_edges'];o=z['H2_I']-w.sum(1)
    if order is not None:
        assert np.array_equal(np.sort(order),np.arange(75))
        t=tree[order]
        for j in range(76):
            assert np.array_equal(t[(t==j).any(1)],tree[(tree==j).any(1)])
        tree=t;q=q[:,order]
        assert np.max(np.abs(decode(q[76:],tree)-z["U"].reshape(-1,N)))<1.e-13
    assert np.all(q>>6==(q>>5)&1)
    return q[:76],q[76:],w,tree,o
def materialize(q,w,o,tree):
    f=ref.load_fixed_shifts()
    return dict(tree_edges=tree,angle_words=q,U=decode(q[76:],tree).reshape(*w.shape[:2],N),W=w,H2_I=w.sum(1)+o,**f)
def energy(u,w,o,q1,tree):
    y=y_of(u,w)
    s,H=summary(raw,y,w,o,decode(q1,tree));s['e2_mHa']=loss(y)
    return s
def setup(src,groups,kmax=6,order=None,seed=720,tries=3,tilt=True):
    q1,q,w,tree,o=start(src,order)
    g,h,e=prices(q,w,tree,tilt)
    print("Source",src,"verified packed e2",e,"tilt",tilt,"stats",stats(),flush=True)
    grid,pr,dp=plan_grid(q,g,h,groups,kmax,seed,tries)
    print("Prices",np.round(4e6*STEP**2*pr,1),flush=True)
    return (q1,q,w,tree,o,g,h,grid,pr,dp)
def initial(state,count,seed,tries=12,profile=None):
    q1,q,w,tree,o,g,h,grid,pr,dp=state
    if profile is None: profile=dp[count][1]
    bill,take,plans=choose(grid,profile,seed,tries=tries)
    z,c=encode_words(q,g,h,plans,76,take)
    assert np.array_equal(take//63,np.arange(len(q))//63)
    assert np.array_equal(np.sort(take),np.arange(len(q)))
    assert np.isclose(c.sum(),bill)
    wp=w.reshape(len(q),-1)[take].reshape(w.shape)
    validate(z,plans,76)
    u=decode(z,tree); y=y_of(u,wp)
    H=raw.base-unpack(o.ravel()@y)
    one,ot=assign1(q1,H,tree,plans)
    validate(one,plans)
    e=loss(y)
    s,_=summary(raw,y,wp,o,decode(one,tree))
    print("Projection",count,profile,"estimated delta e2^2",round(bill*4e6*STEP**2,4),"nchange",(z!=q[take]).sum(),"e2",e,"e1",s['e1_mHa'],"gap",s["E_gap"],"lambda",s['lambda_eff'],flush=True)
    return z,wp,o,tree,one,dict(plans=plans,profile=profile,order2=take,order1=ot,raw_e2=e,raw_e1=s['e1_mHa'],delta_sq=bill*4e6*STEP**2)
def prep():
    x=pack(1.5*np.eye(76));a=pack(raw.base);last=x;k=0
    for it in range(2200):
        d,v=np.linalg.eigh(unpack(x-(a+M@x)/7.5))
        z=pack((v*d.clip(0,2))@v.T)
        diff=z-last
        if (x-z)@diff>0:k=0
        x,last,k=z+(k/(k+3))*diff,z,k+1
        if it>15 and np.linalg.norm(diff)<1.e-9:break
    z=last;gap=raw.g0-2*np.minimum(np.linalg.eigvalsh(raw.base+unpack(M@z)),0).sum()+.5*z@M@z
    print("dual",it,gap,stats(),flush=True)
    assert abs(gap-4.080728572423368)<1e-7
    np.save('density.npy',z)
def pairs():return [list(range(j,j+10)) for j in range(5,75,10)]
if __name__=="__main__":
    if not Path('density.npy').exists():prep()
    state=setup(0,pairs(),7)
    for count in (18,24,28,32,36,40):
        z,w,o,tree,one,meta=initial(state,count,7200+count)
        dump(f"screen/{count}.json",meta)
        np.savez(f"screen/{count}.npz",q=z,w=w,o=o,tree=tree,one=one)
    print(stats())