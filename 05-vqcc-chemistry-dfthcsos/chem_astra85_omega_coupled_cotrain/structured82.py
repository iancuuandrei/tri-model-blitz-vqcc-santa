# SPDX-License-Identifier: Apache-2.0
"""Integer tangent steps for the two-body rows with a joint one-body penalty.
No score from this local objective is ever used for a chemistry receipt.
"""
from polish82 import *
from refit82 import proj
def propose(x,q,w,o,start,P,alpha,anchor=False,limit=220):
    u=decode(q,x.e);v=u[N:];r,b,c=w.shape
    y=tensor(v,w)
    h=x.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(h,u[:N])
    adj=np.empty_like(ev);adj[perm]=proj(u[:N])@pack(e)
    gy=pack(e-(U*adj)@U.T)
    z=(w@o[:,:,None]).reshape(-1)
    H=bank.curvature(q,x.e,w,vals)[N:]
    # Projector adjoint of the two residuals. Use Y(Y^T Y-M), never N^4.
    tmp=(y@y.T)@y-y@x.M
    grad=(4*(w@tmp.reshape(r,c,-1))).reshape(-1,len(I))
    grad+=2*alpha*z[:,None]*gy
    gu=np.empty_like(v)
    for i in range(0,len(v),96):
        sl=slice(i,i+96)
        gu[sl]=2*(unpack(grad[sl])@v[sl,:,None])[:,:,0]
    del tmp,grad
    a=np.zeros_like(v);a[:,0]=1.
    amp=np.empty_like(q[N:],dtype=float);g=np.empty_like(amp)
    co=np.cos(step*q[N:]);si=np.sin(step*q[N:])
    for k,(i,j) in enumerate(x.e):
        amp[:,k]=a[:,i];a[:,j]=si[:,k]*amp[:,k];a[:,i]*=co[:,k]
    for k in range(74,-1,-1):
        i,j=x.e[k]
        g[:,k]=step*amp[:,k]*(co[:,k]*gu[:,j]-si[:,k]*gu[:,i])
        gu[:,i]=co[:,k]*gu[:,i]+si[:,k]*gu[:,j]
    H+=2*alpha*step**2*(z[:,None]*amp)**2
    H=np.maximum(H,1.e-23)
    initial=bank.signed(q[N:]);target=(initial-(g/(2.14*H)).clip(-3,3)).clip(-32,31)
    # Choose the best individual prefix edit, or one complete legal suffix.
    cur=q[N:].copy()
    new=np.rint(target).astype(int);d=new-initial
    gain=-d*(g+H*d);head=start*5
    k=gain[:,:head].argmax(1);a=np.arange(len(cur))
    head_gain=gain[a,k]
    alt=cur.copy()
    alt[a,k]=((cur[a,k].astype(int)+d[a,k])%128).astype('u1')

    # Minimize over a free common XOR per lane. This leaves every locked
    # low-mode and output constraint unchanged, even for long chains.
    other=common_words(cur,target,H,head)
    d=bank.signed(other)-initial[:,head:]
    sg=(-d*(g[:,head:]+H[:,head:]*d)).sum(1)
    use=sg>head_gain
    alt[use]=cur[use];alt[use,head:]=other[use]
    gain=np.maximum(sg,head_gain)
    loc=np.argsort(-gain)[:limit];loc=loc[gain[loc]>1.e-17]
    from accept82 import accept
    trial=q.copy()
    trial[N:],count,_=accept(cur,loc,alt[loc],v,w,x.e,y,x.M,u[:N],e,U,perm,z,alpha)
    return trial,len(loc),count

def common_words(cur,target,H,head):
    total=np.zeros((len(cur),5,64))
    for j in range(head,75,5):
        sl=slice(j,j+5)
        cost=bank.angle_costs(target[:,sl],H[:,sl])
        total+=np.take_along_axis(cost,(cur[:,sl,None]&63)^np.arange(64),axis=2)
    shift=total.argmin(2)
    return np.hstack([bank.physical((cur[:,j:j+5]&63)^shift,cur[:,j:j+5]) for j in range(head,75,5)])
def polish_one_shared(x,q,w,o,start):
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    head=start*5
    q=q.copy()
    rows=decode(q[:N],x.e)
    err,ev,U,vals,perm=matched(h,rows)
    g=4*vals[:,None]*(rows@err);a=np.zeros_like(rows);a[:,0]=1.
    amp=np.empty((N,75));grad=np.empty_like(amp)
    c=np.cos(step*q[:N]);s=np.sin(step*q[:N])
    for k,(i,j) in enumerate(x.e):
        amp[:,k]=a[:,i];a[:,j]=s[:,k]*amp[:,k];a[:,i]*=c[:,k]
    for k in range(74,-1,-1):
        i,j=x.e[k]
        grad[:,k]=step*amp[:,k]*(c[:,k]*g[:,j]-s[:,k]*g[:,i])
        g[:,i]=c[:,k]*g[:,i]+s[:,k]*g[:,j]
    H=2*(vals[:,None]*amp*step)**2
    target=(bank.signed(q[:N])-grad/np.maximum(2.06*H,1e-14)).clip(-32,31)
    t=q[:N].copy();t[:,head:]=common_words(t,target,H,head)
    v=decode(t,x.e);best=(err**2).sum()
    for i in np.flatnonzero((t!=q[:N]).any(1)):
        old=rows[i].copy();rows[i]=v[i]
        _,ix=linear_sum_assignment(-np.abs(rows@U))
        val=np.sum(((rows.T*ev[ix])@rows-h)**2)
        if val<best:best=val;q[i]=t[i]
        else:rows[i]=old
    q[:N],_=free_one(h,q[:N],x.e,head,3)
    return q
def polish(x,q,w,o,m,L,n,source,dest,iters,alpha):
    P=bank.output_basis(m,82);start=14-n;t=time.time()
    old=q.copy();trace=[]
    for it in range(iters):
        q,loc,take=propose(x,q,w,o,start,P,alpha,False,200 if it<4 else 120)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,start)
        trace.append((loc,take))
    for k in range(15-n,15):
        p,c=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        assert np.array_equal(p^c,old[:,5*k-5:5*k]^old[:,5*k:5*k+5])
        bank.materialize(bank.pack5(p^c),P,L)
        assert modes(p,c)==(m,L)
    assert np.array_equal(plant(plant(q,x.e,GA*0),x.e,GA),q)
    path='tables/'+dest+'.npz'
    store_table(path,q,x.e,w,o)
    save('results/'+dest+'.json',dict(m=m,L=L,P=P.tolist(),followers=n,source=source,trace=trace,
        alpha=alpha,steps=iters,elapsed=time.time()-t,peak=check()))
    readback([path])
def run(src,dest,steps,alpha):
    x=inputs();z=np.load('tables/'+src+'.npz');w=z['W']
    info=json.loads(Path('results/'+src+'.json').read_text())
    polish(x,z['angle_words'],w,z['H2_I']-w.sum(1),info['m'],info['L'],info.get('followers',1),src,dest,steps,alpha)
if __name__=='__main__':
    for s in sys.argv[1:]:
        src,dest,t,a=s.split(',')
        run(src,dest,int(t),float(a))
