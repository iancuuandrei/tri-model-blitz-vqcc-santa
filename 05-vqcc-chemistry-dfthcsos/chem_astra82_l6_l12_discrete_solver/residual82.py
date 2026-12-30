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
    code=[];prices=[];labels=[]
    for j in range(start,15):
        sl=slice(5*j,5*j+5)
        labels.append(bank.syndrome(cur[:,sl],P))
        p,word=bank.prices(bank.angle_costs(target[:,sl],H[:,sl]),P)
        prices.append(p);code.append(word)
    tags=np.stack(labels);S=prices[0].shape[1]
    total=np.zeros_like(prices[0])
    for j,p in enumerate(prices):total+=np.take_along_axis(p,tags[j,:,None]^np.arange(S),axis=1)
    change=np.zeros(len(v),int) if anchor else total.argmin(1)
    suffix=[]
    for j,bins in enumerate(code):
        payload=bank.unpack5(bins[a,change^tags[j]])
        suffix.append(bank.physical(payload,cur[:,head+5*j:head+5*j+5]))
    other=np.hstack(suffix);d=bank.signed(other)-initial[:,head:]
    sg=(-d*(g[:,head:]+H[:,head:]*d)).sum(1)
    use=sg>head_gain
    alt[use]=cur[use];alt[use,head:]=other[use]
    gain=np.maximum(sg,head_gain)
    loc=np.argsort(-gain)[:limit];loc=loc[gain[loc]>1.e-17]
    from accept82 import accept
    trial=q.copy()
    trial[N:],count,_=accept(cur,loc,alt[loc],v,w,x.e,y,x.M,u[:N],e,U,perm,z,alpha)
    return trial,len(loc),count
def tune(source,dest,steps,alpha=.10):
    t=time.time();x=inputs()
    z=dict(np.load('tables/'+source+'.npz'))
    q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    meta=json.loads(Path('results/'+source+'.json').read_text())
    P=np.asarray(meta['P'],'u1')
    n=meta.get('followers',1);start=14-n;anchor=source.startswith('pk')
    trace=[]
    for it in range(steps):
        q,loc,suf=propose(x,q,w,o,start,P,alpha,anchor,200 if it<4 else 120)
        y=tensor(decode(q[N:],x.e),w)
        w,o=gap_retract(x,y,w,o)
        q,k=polish_grid(x,q,w,o,start,P,rounds=2,anchor=anchor)
        trace.append((loc,suf,k))
        print(dest,it,trace[-1],time.time()-t,rss(),flush=True)
    for k in range(15-n,15):
        p,c=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
        bank.materialize(bank.pack5(p^c),P,15)
        assert modes(p,c)==(len(P),15)
    assert np.array_equal(plant(plant(q,x.e,GA*0),x.e,GA),q)
    path='tables/'+dest+'.npz'
    store_table(path,q,x.e,w,o)
    meta.update(source_name=source,trace_integer=trace,alpha_integer=alpha,steps=steps,peak_integer=check())
    save('results/'+dest+'.json',meta)
    readback([path])
if __name__=='__main__':
    for s in sys.argv[1:]:
        src,dest,n,a=s.split(',')
        tune(src,dest,int(n),float(a))

