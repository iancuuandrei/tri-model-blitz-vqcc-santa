# SPDX-License-Identifier: Apache-2.0
from campaign import *

counts=(1,2,4,6,8,10,12,14)
def columns(js):
    locked=np.zeros(75,bool)
    for j in js:locked[j*5-5:j*5+5]=True
    return locked

def score(x,e,w):
    return energy(factors(decode(x[76:],e).reshape(*w.shape[:2],76),w),MP)

def order(name,x,q,e,w,m,r,l):
    label=f'sense_{name}_{r}_{l}'
    if Path(label+'.json').exists():return json.loads(Path(label+'.json').read_text())['order']
    tests={}
    for j in range(1,15):
        z=project(x,q,m,{j:(r,MASKS[l])})
        a=x.copy()
        ix=columns([j])
        a[:,ix]=z[:,ix]
        tests[j]=score(a,e,w)
    js=sorted(tests,key=tests.get)
    emit(label,dict(order=js,single_e2=tests))
    return js

def fg(x,e,w):
    u=decode(x,e).reshape(*w.shape[:2],76)
    y=factors(u,w)
    m=np.load(MP,mmap_mode='r')
    # Frobenius squared gradient with respect to the packed factors.
    a=y@y.T
    z=a@y
    value=float(np.einsum('ij,ij',a,a))
    del a
    for i in range(0,len(y),96):
        b=y[i:i+96]@m
        z[i:i+96]-=b
        value-=2*np.einsum('ij,ij',b,y[i:i+96])
    value+=np.einsum('ij,ij',m,m)
    del m,y,b
    z=z.reshape(len(w),w.shape[2],D)
    v=np.empty_like(u)
    for j in range(len(w)):
        v[j]=8*(full(w[j]@z[j])@u[j,:,:,None])[:,:,0]
    v=v.reshape(-1,76)
    u=u.reshape(-1,76)
    g=np.empty_like(x)
    for j in reversed(range(75)):
        p,c=e[j]
        cs=np.cos(x[:,j]*STEP)
        sn=np.sin(x[:,j]*STEP)
        g[:,j]=STEP*(v[:,c]*u[:,p]-v[:,p]*u[:,c])
        v[:,p]=v[:,p]*cs+v[:,c]*sn
        u[:,p]=u[:,p]*cs+u[:,c]*sn
    return value,g

def refit(x,e,w,m,locked,n=3):
    free=np.broadcast_to(~locked,x[76:].shape)
    if not free.any() or not n:return x,[]
    a=x[76:].copy()
    scale=1/(STEP*np.sqrt(2*np.maximum(m[76:][free],1e-10)))
    v,g=fg(a,e,w)
    g=g[free]*scale
    hist=[]
    trace=[float(v)]
    dot=lambda a,b:np.dot(a.ravel(),b.ravel())
    for _ in range(n):
        d=g.copy()
        al=[]
        for s,y,rho in reversed(hist):
            alpha=rho*dot(s,d)
            al.append(alpha)
            d-=alpha*y
        if hist:d*=dot(s,y)/dot(y,y)
        else:d*=.15
        for (s,y,rho),alpha in zip(hist,reversed(al)):d+=s*(alpha-rho*dot(y,d))
        step=np.clip(-d*scale,-1.,1.)
        for t in (1.,.2,.04):
            b=a.copy()
            b[free]+=t*step
            f,h=fg(b,e,w)
            if f<v:break
        else:break
        h=h[free]*scale
        s=t*step/scale
        y=h-g
        if dot(s,y)>1e-25:hist.append((s,y,1/dot(s,y)))
        hist=hist[-3:]
        a,g,v=b,h,f
        trace.append(float(v))
    return np.vstack((x[:76],a)),trace

def stage(name,x,q,e,w,o,m,r,l,js,steps=2):
    k=len(js)
    label=f'curve_{name}_{r}_{l}_{k}'
    if Path(label+'.json').exists():return
    profile={j:(r,MASKS[l]) for j in js}
    z=project(x,q,m,profile)
    lock=columns(js)
    a=x.copy()
    a[:,lock]=z[:,lock]
    # At the grid the parity penalty is exactly zero and remains so.
    # Optimize unlocked continuous directions between PSD sweeps.
    a[76:,lock]=((a[76:,lock]+64)%128-64)
    u=decode(a[76:],e).reshape(*w.shape[:2],76)
    v=psd(u,w,2)
    a,trace=refit(a,e,v,m,lock,steps)
    st,v,b=measure(a,e,v,o,3,2)
    grid=words(a)
    assert np.array_equal(grid[:,lock],z[:,lock])
    if lock.all():g=st
    else:g,_,_=measure(grid.astype(float),e,v,b,2,2)
    emit(label,dict(**st,discrete=g,rank=r,L=l,k=k,order=js,audit=audit(grid,profile),n_locked=int(lock.sum()),trace=trace))
def run(name,which):
    x,q,e,w,o=read(name)
    m=stiffness(x,e,w)
    if not Path(f'control_{name}.json').exists():
        st,_,_=measure(x,e,w,o,0,0)
        emit(f'control_{name}',st)
    for r,l in [menu[i] for i in which]:
        js=order(name,x,q,e,w,m,r,l)
        for k in (14,1,12,2,4,6,8,10):stage(name,x,q,e,w,o,m,r,l,js[:k])
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2:])))

