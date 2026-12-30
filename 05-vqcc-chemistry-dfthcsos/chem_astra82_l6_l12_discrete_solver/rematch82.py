# SPDX-License-Identifier: Apache-2.0
"""Hungarian row reassignment with gauge-dependent destinations.
Each feasible source/destination pair is priced only after replanting the
destination gauge. Labels are initialized by extending the previous suffix.
"""
from polish82 import *
def across(x,n,P,H,order,prior,loops=7):
    d=n+1;S=1<<(30-len(P))
    lab=np.zeros((len(G),d),'u2')
    lab[:,-prior.shape[1]:]=prior
    groups=[(0,N)]+[(N+127*i,127) for i in range(11)]
    ids=[];gids=[];pos=np.full((A,len(G)),-1,int)
    for start,size in groups:
        take=np.arange(start,start+size)
        for h in np.unique(take//16):
            pos[take,h]=len(ids)+np.arange(size)
            ids.extend(take);gids.extend([h]*size)
    ids=np.array(ids);gids=np.array(gids)
    Q=plant(x.q[ids],x.e,G[gids])
    if len(ids)*d*S>20_000_000:raise ValueError('capacity')
    pr=np.empty((d,len(ids),S))
    for k,j in enumerate(range(14-n,15)):
        sl=slice(5*j,5*j+5)
        for i in range(0,len(ids),1200):
            ix=slice(i,i+1200)
            pr[k,ix]=bank.prices(bank.angle_costs(bank.signed(Q[ix,sl]),H[ids[ix],sl]),P,False)[0]
    trace=[]
    for it in range(loops+1):
        chosen=pos[order,np.arange(A)//16]
        assert (chosen>=0).all()
        lab,_,v=bank.joint(pr[:,chosen,:],lab,3)
        trace.append([float(v[:N].sum()),float(v[N:].sum())])
        if it==loops:break
        total=np.zeros((len(ids),S))
        for k in range(d):
            for i in range(0,len(ids),1024):
                ix=slice(i,i+1024)
                total[ix]+=np.take_along_axis(pr[k,ix],lab[gids[ix],k,None]^np.arange(S),axis=1)
        cost=total.min(1);nxt=order.copy()
        for start,size in groups:
            take=np.arange(start,start+size)
            mat=cost[pos[take[:,None],take//16]]
            nxt[take]=start+linear_sum_assignment(mat.T)[1]
        if np.array_equal(nxt,order):break
        order=nxt
    assert np.all(np.diff(np.sum(trace,axis=1))<1e-12)
    return order,lab,trace
def run(m,ns):
    x=inputs();P=bank.output_basis(m,82);H=weighted(x,.12)
    order,labels,bill=endpoint_order(x,P,H)
    labels=labels[:,None]
    for n in ns:
        t=time.time();name=f'r_{m}_15_{n:02d}'
        order,labels,trace=across(x,n,P,H,order,labels)
        q,w,labels,v=chain(x,n,P,H,order,labels)
        print(name,'project',time.time()-t,trace[0],trace[-1],flush=True)
        age=5*(14-n)
        q,w,o,fit=stable(x,q,w,x.o,age,its=105,alpha=.065)
        q,b=polish_grid(x,q,w,o,14-n,P,rounds=10)
        q,w,o,fit2=stable(x,q,w,o,age,its=80,alpha=.18,frac=0.,eta=1.6e-6,rounds=10,psd=False)
        q,added=polish_grid(x,q,w,o,14-n,P,rounds=10)
        for k in range(15-n,15):
            prev,post=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
            bank.materialize(bank.pack5(prev^post),P,15)
            assert modes(prev,post)==(m,15)
        path='tables/'+name+'.npz'
        store_table(path,q,x.e,w,o)
        info=dict(m=m,L=15,followers=n,order=order.tolist(),P=P.tolist(),labels=labels.tolist(),trace=trace,
             one_penalty=v[:N].sum(),two_penalty=v[N:].sum(),fit=fit,second=fit2,edits=b+added,
             elapsed=time.time()-t,peak=check())
        save('results/'+name+'.json',info)
        readback([path])
if __name__=='__main__':run(int(sys.argv[1]),[int(i) for i in sys.argv[2:]])
