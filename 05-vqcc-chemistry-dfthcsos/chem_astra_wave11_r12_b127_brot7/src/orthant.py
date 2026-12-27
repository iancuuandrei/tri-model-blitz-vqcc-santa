# SPDX-License-Identifier: Apache-2.0
"""Orthant-wise L-BFGS on free weights in an offset-preserving chart.
One dependent column per group is eliminated exactly. The L1 subgradient
uses column-specific multipliers from the squared one-norm normalization.
"""
from evaluate import *
from hashlib import sha256
def solve(src,dst,mu=2.2e-6,goal=.019993):
    z=dict(np.load(src+'.npz',allow_pickle=False))
    U=z['U'];W=z['W'];O=z['H2_I']-W.sum(1)
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    R,B,C=W.shape
    P=U[:,:,i]*U[:,:,j]*fac;PP=P.reshape(R*B,-1)
    K=(PP@PP.T).reshape(R,B,R,B).transpose(0,2,1,3).copy()
    KT=K.transpose(0,1,3,2)
    D=W@W.transpose(0,2,1)
    Y=makeY(U,W);E=Y.T@Y-M
    Z=(P@E)@P.transpose(0,2,1)
    start=(E*E).sum()
    V=math.reconstruct_u_vectors(z['angle_words'][:76]/64,z['tree_edges'])
    p=np.argmax(abs(O),axis=1)
    free=np.ones_like(W,dtype=bool);free[np.arange(R),:,p]=False
    fixed=~free
    t=O[:,None,:]/O[np.arange(R),p,None,None]
    def material(x):
        d=np.where(free,x-W,0.)
        return W+d-fixed*(d*t).sum(2,keepdims=True)
    def fg(x):
        w=material(x)
        delta=w@w.transpose(0,2,1)-D
        resp=(K@delta[None]@KT).sum(1)
        err2=start+((resp+2*Z)*delta).sum()
        s=w.sum(1,keepdims=True)+O[:,None,:]
        norm=abs(w).sum(1,keepdims=True)+abs(s)
        charge=.25*(norm**2).sum()
        alpha=.5*mu*norm
        g=(resp+Z)@w+alpha*(np.sign(s)+fixed*np.sign(w))
        g=(g-t*(g*fixed).sum(2,keepdims=True))*free
        pg=np.where(x!=0,g+alpha*np.sign(x),np.sign(g)*np.maximum(abs(g)-alpha,0.))*free
        return .25*err2+mu*charge,g,pg,float(np.sqrt(err2)),float(charge)
    H=K[np.arange(R),np.arange(R)]
    diag=(W.transpose(0,2,1)@H@W).diagonal(axis1=1,axis2=2)[:,None,:]
    inv=1./(diag+((fixed*diag).sum(2,keepdims=True))*t*t+.00015)
    dot=lambda a,b:float((a*b).sum())
    x=W.copy()
    val,g,v,e,c=fg(x);hist=[];records=[]
    best=(c,W.copy())
    for it in range(160):
        q=v.copy();a=[]
        for s,y,rho in reversed(hist):
            al=dot(q,s)*rho;q-=al*y;a.append(al)
        scale=1.
        if hist:
            s,y,_=hist[-1];scale=np.clip(dot(s,y)/dot(y,inv*y),1.e-6,3.)
        q*=inv*scale
        for (s,y,rho),aa in zip(hist,reversed(a)):q+=s*(aa-rho*dot(y,q))
        direction=np.where(v*q>0,-q,0.)
        side=np.where(x==0,-np.sign(v),np.sign(x))
        step=1.
        for bt in range(19):
            u=x+step*direction
            u=np.where(u*side>0,u,0.)
            f1,g1,v1,e1,c1=fg(u)
            d=u-x
            if f1<val+1.e-4*dot(d,v):break
            step*=.4
        else:break
        y=g1-g
        if dot(y,d)>1e-22:hist=(hist+[(d,y,1./dot(y,d))])[-12:]
        x,val,g,v,e,c=u,f1,g1,v1,e1,c1
        if e<goal and c<best[0]:best=(c,material(x))
        if it%10==0 or it==159:
            rec=dict(it=it,e=e,charge=c,step=step,zeros=int((x==0).sum()))
            print(src,rec,flush=True);records.append(rec)
        if e>=goal:break
    w=best[1];y=makeY(U,w)
    assert np.max(abs(w@O[...,None]-W@O[...,None]))<1e-11
    r=metrics(A-unpack(O.ravel()@y),G,w,O,V,np.linalg.norm(y.T@y-M))
    assert r['pass_metrics'] and r['error_2']<goal
    z.update(W=w,H2_I=O+w.sum(1));np.savez(dst+'.npz',**z)
    print(dst,r,flush=True)
    Path(dst+'.json').write_text(json.dumps(dict(**r,mu=mu,history=records,sha256=sha256(Path(dst+'.npz').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':solve(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:]))
