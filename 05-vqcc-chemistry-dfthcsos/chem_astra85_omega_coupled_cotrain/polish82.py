# SPDX-License-Identifier: Apache-2.0
"""Optimize one-body residual using exact conditional syndrome proposals."""
from chain82 import *
def polish_grid(x,q,w,o,start,P,rounds=12,anchor=False):
    q=q.copy()
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    locked=q[:N,5*start:].copy()
    synd=np.stack([bank.syndrome(q[:N,j*5:j*5+5],P) for j in range(start,15)])
    labels=synd^synd[0]
    assert np.array_equal(labels,labels[:,np.arange(N)//16*16])
    label=labels[:,::16].T
    accept=0
    for it in range(rounds):
        v=decode(q[:N],x.e)
        err,_,_,vals,perm=matched(h,v)
        v0=v.copy()
        grad=(4*vals[:,None])*(v@err)
        a=np.zeros((N,N));a[:,0]=1.
        amp=np.empty((N,75));g=np.empty_like(amp)
        c=np.cos(step*q[:N]);s=np.sin(step*q[:N])
        for k,(i,j) in enumerate(x.e):
            amp[:,k]=a[:,i];a[:,j]=s[:,k]*amp[:,k];a[:,i]=c[:,k]*amp[:,k]
        for k in range(74,-1,-1):
            i,j=x.e[k]
            g[:,k]=step*amp[:,k]*(c[:,k]*grad[:,j]-s[:,k]*grad[:,i])
            grad[:,i]=c[:,k]*grad[:,i]+s[:,k]*grad[:,j]
        H=2*(vals[:,None]*amp*step)**2
        y=bank.signed(q[:N])
        z=y-g/np.maximum(2*H*(1.025 if it%3 else 1.18),1e-14)
        z=z.clip(-32,31)
        price=[];code=[]
        for k in range(start,15):
            sl=slice(5*k,5*k+5)
            t=bank.angle_costs(z[:,sl],H[:,sl])
            a,b=bank.prices(t,P)
            price.append(a);code.append(b)
        if anchor:
            u=synd[0]
        else:
            _,u,_=bank.joint(np.stack(price),label,0)
        q1=q[:N].copy()
        for k in range(start,15):
            sl=slice(5*k,5*k+5)
            if k==start and anchor:continue
            val=code[k-start][np.arange(N),u^labels[k-start]]
            q1[:,sl]=bank.physical(bank.unpack5(val),q1[:,sl])
        trial=decode(q1,x.e)
        # Exact branch/cost for every accept, with a precomputed eigensystem.
        base=np.vdot(err,err)
        eig,U=np.linalg.eigh(h)
        for i in np.flatnonzero((q1!=q[:N]).any(1)):
            v[i]=trial[i]
            _,match=linear_sum_assignment(-np.abs(v@U))
            res=(v.T*eig[match])@v-h
            cost=np.vdot(res,res)
            if cost<base-1.e-15:
                base=cost;q[i]=q1[i];accept+=1
            else:v[i]=v0[i]
        q[:N],b=free_one(h,q[:N],x.e,start*5,2)
        accept+=b
    return q,accept
def polish_table(x,source,dest,n=1,anchor=False,redo=False):
    z=dict(np.load('tables/'+source+'.npz'))
    q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    info=json.loads(Path('results/'+source+'.json').read_text())
    P=np.asarray(info['P'],'u1')
    start=14-n;old=q.copy()
    t=time.time()
    q,b=polish_grid(x,q,w,o,start,P,rounds=12,anchor=anchor)
    if redo:
        q,w,o,extra=stable(x,q,w,o,5*start,its=90,alpha=.22,frac=0.,eta=1.6e-6,rounds=10,psd=False)
        q,added=polish_grid(x,q,w,o,start,P,rounds=10,anchor=anchor)
        b+=added
        info['second']=extra
    assert np.array_equal(q[N:],old[N:])
    if anchor:assert np.array_equal(q[:,start*5:start*5+5],old[:,start*5:start*5+5])
    for k in range(start+1,15):
        p,c=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        bank.materialize(bank.pack5(p^c),P,15)
        assert modes(p,c)==(len(P),15)
    info.update(polish=b,anchor=anchor,peak_polish=check(),polish_s=time.time()-t)
    save('results/'+dest+'.json',info)
    path='tables/'+dest+'.npz'
    store_table(path,q,x.e,w,o);print(dest,b,time.time()-t,flush=True)
    return path
if __name__=='__main__':
    x=inputs()
    for spec in sys.argv[1:]:
        item,n,a,r=spec.split(',')
        readback([polish_table(x,item,'p'+item,int(n),bool(int(a)),bool(int(r)))])
