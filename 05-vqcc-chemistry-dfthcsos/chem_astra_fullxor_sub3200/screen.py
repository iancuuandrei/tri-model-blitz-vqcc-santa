# SPDX-License-Identifier: Apache-2.0
"""Screen gauge freedoms, one-bit relations, and projected weight directions."""
from synth import *
from chem import decode, N, pack as projectors, factors,step,scale,square,i,j
from scipy.optimize import linear_sum_assignment
ref=Path('reference.npz')
if not ref.exists():ref=Path('../chem_astra_8_127_50/reference.npz')
def metrics(u,w,o,G,h,const):
    x=factors(u[76:].reshape(9,127,76),w)
    r=x.T@x-G
    y=h-square(o.ravel()@x)
    d,Q=np.linalg.eigh(y)
    aa,bb=linear_sum_assignment(-abs(u[:76]@Q))
    matched=np.zeros_like(d);matched[aa]=d[bb]
    e=np.linalg.norm(y-u[:76].T@(matched[:,None]*u[:76]))
    ep=np.linalg.norm(r)
    gap=float(const)+abs(d).sum()-d.sum()+.5*np.sum(o**2)
    lam=abs(d).sum()+.25*((abs(o+w.sum(1))+abs(w).sum(1))**2).sum()
    return dict(error_1=float(e),error_2=float(ep),E_gap=float(gap),Lambda=float(lam),lambda_eff=float(np.sqrt(gap*(2*lam-gap))))
def guide():
    z=dict(np.load('guarded.npz'))
    w=z['W'];o=z['H2_I']-w.sum(1);t=z['angle_words'];tree=z['tree_edges']
    refdata=dict(np.load(ref));G=refdata['G']
    v=decode(t*step,tree)
    u=v[76:].reshape(9,127,76)
    x=factors(u,w)
    r=x.T@x-G
    y=projectors(u)
    g=y@((x@r).reshape(9,45,-1).swapaxes(1,2))
    wr=(w@o[...,None])*o[:,None,:]/(o**2).sum(1)[:,None,None]
    g-=(g@o[...,None])*o[:,None,:]/(o**2).sum(1)[:,None,None]
    print('init',metrics(v,w,o,**refdata),'grad',np.linalg.norm(g),'sparsity',np.mean(abs(w)<1e-8),flush=True)
    for a in [1.e-6,1.e-5,1.e-4,1.e-3]:
        print(a,metrics(v,w-a*g/np.linalg.norm(g),o,**refdata),flush=True)
    # Exact first-order rank-two changes and Gauss-Newton diagonal for
    # both neighbors on all low bits. Use them only for proposal ordering.
    q=(w@x.reshape(9,45,-1)).reshape(1143,-1)
    qr=q@r
    qc=(w**2).sum(2).reshape(-1)
    cost=[]
    for b in range(3):
        vec=[]
        a=np.zeros((1143,76));a[:,0]=1.
        tm=t[76:]
        co,si=np.cos(tm*step),np.sin(tm*step)
        for k,(p,l) in enumerate(tree):
            amp=a[:,p].copy()
            a[:,l]=amp*si[:,k];a[:,p]*=co[:,k]
            val=tm[:,k]
            new=val^(1<<b)
            d=a.copy()
            d[:,l]=amp*(np.sin(new*step)-si[:,k])
            d[:,p]=amp*(np.cos(new*step)-co[:,k])
            rest=set(range(76))-{int(p),int(l)}
            d[:,list(rest)]=0
            active={p,l}
            for h,(pa,ch) in enumerate(tree[k+1:],k+1):
                if pa in active:
                    d[:,ch]=d[:,pa]*si[:,h]
                    d[:,pa]*=co[:,h]
                    active.add(ch)
            I=np.array(sorted(active))
            u0=v[76:];u1=u0+d
            dr=np.sum(d*d,1)
            dp=2*dr-.5*dr**2
            def delta(Q):
                T=Q[:,np.maximum(I[:,None],np.arange(76))*(np.maximum(I[:,None],np.arange(76))+1)//2+np.minimum(I[:,None],np.arange(76))]
                T=T/np.where(I[:,None]==np.arange(76),1.,np.sqrt(2.))
                return np.einsum('bi,bij,bj->b',d[:,I],T,u1+u0,optimize=False)
            dq=delta(q)
            vr=4*delta(qr)+2*(dp*np.sum(q*q,axis=1)+dq**2)+4*qc*dq*dp+qc**2*dp**2
            vec.append(vr)
        cost.append(np.array(vec).T)
        print('bit',b,'negative',np.sum(cost[-1]<-1e-14),'sum',np.sum(cost[-1][cost[-1]<-1e-14])*1e6,'mHa2',flush=True)
    np.save('sensitivity.npy',np.array(cost))
    print('lowest diagonal costs for an extra parity of 5 bits by group, mHa squared')
    for b in range(3):
        print(b,np.round(np.minimum.reduce(np.maximum(0,cost[b]).reshape(-1,15,5),axis=2).sum(0)*5e5,4))
if __name__=='__main__':guide()
