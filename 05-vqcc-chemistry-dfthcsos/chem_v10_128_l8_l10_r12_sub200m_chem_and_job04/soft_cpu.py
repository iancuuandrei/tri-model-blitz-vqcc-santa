# SPDX-License-Identifier: Apache-2.0
"""Explicit derivatives for a short CPU homotopy before exact locking."""
from scaling import *
def penalty(a,b,ds,masks):
    # a is the fixed predecessor, b the continuous follower in word units.
    N=len(b)
    prior=1-2*smooth_bits(a)
    F=prior*(1-2*smooth_bits(b))
    u=b[...,None]%1
    n=np.floor(b)
    df=-12*u*(1-u)*prior*(smooth_bits(n+1)-smooth_bits(n))
    grad=np.zeros_like(F)
    value=0.
    for mask in masks:
        ix=np.arange(0,N-mask,16)[:,None]+[i for i in range(16) if i&mask==i]
        bits=F[ix]
        prefix=np.ones_like(bits[:,0])
        suffix=np.cumprod(bits[:,::-1],axis=1)[:,::-1]
        for j in range(len(ix[0]) if len(ix) else 0):
            grad[ix[:,j]]-=.5*prefix*(suffix[:,j+1] if j+1<ix.shape[1] else 1.)
            prefix*=bits[:,j]
        value+=.5*(1-suffix[:,0]).sum()
    for k,d in enumerate(ds):
        ix=np.flatnonzero(np.arange(N)%16!=0)
        first=ix//16*16
        v=F[:,k,:d]
        value+=.5*(1-v[ix]*v[first]).sum()
        grad[ix,k,:d]-=.5*v[first]
        np.add.at(grad[:,k,:d],first,-.5*v[ix])
    return value,(df*grad).sum(2)

def relaxed(x,q,cost,profile):
    from scipy.optimize import minimize
    z=q.copy()
    trace=[]
    for j,(r,masks) in sorted(profile.items()):
        s=slice(5*j,5*j+5)
        p=z[:,5*j-5:5*j].astype(float)
        m=cost[:,s]
        ds=depths(r,m)
        anchor=(x[:,s]+64)%128-64
        strength=np.clip(m/np.mean(m),.005,100.)
        def loss(v):
            a=v.reshape(anchor.shape)
            val,g=penalty(p,a,ds,masks)
            d=a-anchor
            return .5*np.sum(strength*d*d)+rate*val,(strength*d+rate*g).ravel()
        guess=anchor
        for rate in (.02,.2):
            opt=minimize(loss,guess.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':3,'maxcor':3})
            guess=opt.x.reshape(anchor.shape).clip(-32,31)
        before=penalty(p,anchor,ds,masks)[0]
        after=penalty(p,guess,ds,masks)[0]
        trace.append((j,float(before),float(after)))
        for k,d in enumerate(ds):z[:,5*j+k]=project_lane(guess[:,k],p[:,k].astype('u1'),m[:,k],int(d),masks)
    return z,trace
def run_soft(name,j,r,l,count):
    label=f'soft_{name}_{r}_{l}_{count}'
    x,q,e,w,o=read(name)
    m=stiffness(x,e,w)
    js=json.loads(Path(f'sense_{name}_{r}_{l}.json').read_text())['order'][:count] if name in ('15','24') else list(range(1,15))
    profile={k:(r,MASKS[l]) for k in js}
    z,trace=relaxed(x,q,m,profile)
    a=x.copy()
    lock=columns(list(profile))
    a[:,lock]=(z[:,lock].astype(float)+64)%128-64
    v=psd(decode(a[76:],e).reshape(*w.shape[:2],76),w,2)
    a,lb=refit(a,e,v,m,lock,3)
    st,v,b=measure(a,e,v,o,3,4,allow_off_gap=True)
    if not lock.all():g,_,_=measure(words(a).astype(float),e,v,b,3,4,allow_off_gap=True)
    else:g=st
    emit(label,dict(**st,discrete=g,trace=trace,lb=lb,audit=audit(z,profile)))
if __name__=='__main__':
    name=sys.argv[1]
    if len(sys.argv)>2:
        for i in map(int,sys.argv[2:]):
            for count in (14,2,4,6,8,10,12):
                r,l=menu[i]
                if not Path(f'soft_{name}_{r}_{l}_{count}.json').exists():run_soft(name,14,r,l,count)
    elif name in ('22','26'):
        run_soft(name,14,16,10 if name=='22' else 8,14)
    else:
        for i in (0,1,3,4,5,6):
            if Path(f'sense_{name}_{menu[i][0]}_{menu[i][1]}.json').exists():run_soft(name,14,*menu[i],1)
