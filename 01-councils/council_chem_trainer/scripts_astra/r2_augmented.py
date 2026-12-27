"""Directional derivative of the augmented fixed-witness certificate under (W,offset) changes."""
from r2_opus import *
def joined(w,o):
    return np.vstack((w,-(w.sum(axis=0)+o)))
def test_one(w,b,gen):
    o=b-w.sum(axis=0)
    x=joined(w,o)
    g=x@x.T
    t,q=np.linalg.eigh(abs(g))
    p=q[:,t<-1.e-10];p=p@p.T
    p/=max(np.max(p-np.diag(np.diag(p))),1.e-8)*(1.+1.e-9)
    assert np.vdot(p,abs(g))<0
    def fixed(w,o):
        x=joined(w,o);k=x@x.T
        return np.maximum(-k,0.).sum()-.5*np.vdot(p,abs(k))
    r=((1.-p)*np.sign(g)-1.)@x
    dw=r[:-1]-r[-1]
    do=-r[-1]
    assert abs(core(x[None,:,:])['total']-fixed(w,o))<1.e-9
    rows=[]
    for mode in ('w','o','joint'):
        u=gen.standard_normal(w.shape);v=gen.standard_normal(o.shape)
        u/=np.linalg.norm(u);v/=np.linalg.norm(v)
        if mode=='w':v.fill(0)
        if mode=='o':u.fill(0)
        analytic=np.vdot(dw,u)+np.vdot(do,v)
        h=1.e-6
        for _ in range(24):
            if all(np.array_equal(np.sign(g),np.sign(z@z.T)) for z in (joined(w+h*u,o+h*v),joined(w-h*u,o-h*v))):break
            h*=.5
        else: raise ValueError('nonsmooth point')
        measured=(fixed(w+h*u,o+h*v)-fixed(w-h*u,o-h*v))/(2*h)
        err=abs(analytic-measured)/max(1.,abs(analytic))
        rows.append(dict(mode=mode,h=h,analytic=analytic,central=measured,error=err))
    return rows
if __name__=='__main__':
    source=op/'runs'/'r11-soft'/'submission.npz'
    z=np.load(source,allow_pickle=False)
    gen=np.random.default_rng(411)
    rows=[]
    for k,(w,b) in enumerate(zip(z['W'],z['H2_I'])):
        try:cur=test_one(w,b,gen)
        except ValueError:continue
        rows.extend(dict(group=k,**row) for row in cur)
    assert len(rows)>=3
    err=max(row['error'] for row in rows)
    print(len(rows),err,peak())
    save('r2_augmented.json',dict(sha=sha(source),data=rows,max_error=err,peak=peak()))
