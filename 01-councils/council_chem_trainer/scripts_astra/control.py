"""Controlled historical-penalty analogue and projector-span ablation; use the same hard tail as matched.py."""
import engine
from matched import *
from algebra import outside
base_fg=engine.fg
def extended(x,w,tree=None,flat=None,pen=None):
    if tree or flat is None or len(flat)==2:return base_fg(x,w,tree,flat,pen)
    kind,v,dep,loc,price=flat
    f,g,state=base_fg(x,w,None,(v,dep),None)
    ga,gw=split(g,N)
    if kind=='legacy':
        # Re-evaluate the localized penalty and smooth signed-column cost from the previous work.
        ipr=1./(x**4).sum(1,keepdims=True)
        a=np.sqrt(x*x+1.e-6);b=np.sqrt(w*w+1.e-12)
        s=w.sum(1,keepdims=True);q=np.sqrt(s*s+1.e-12);h=b.sum(1,keepdims=True)+.465*q
        f+=price/16.*np.sum(h*h-1.465**2*q*q)+.5e-7*dot(w,w)+loc*(ipr.sum()+.5*a.sum())
        ga+=project(loc*(-4*x**3*ipr**2+.5*x/a),x)
        gw+=price/8.*(h*w/b+(.465*h-1.465**2*q)*s/q)+1.e-7*w
    else:
        h,d=outside(pack(x))
        f+=.25*price*h
        ga+=project(.25*price*vjp(x,d),x)
    return f,g,state
def fit(seed,kind):
    u,w=start(seed);T=Tree(u,w);t=time.process_time();ar=0;ev=0
    engine.fg=extended
    try:
        if kind=='legacy':
            times=np.cumsum([3000,3300,2400,4400,5400])/18500
            for k,(risk,loc,p) in enumerate([(1.3e-6,5.5e-9,4.e-6),(4.e-7,1.25e-9,1.6e-6),
                                               (7.e-8,2.4e-10,7.e-7),(3.e-7,1.2e-9,1.3e-6),(2.e-8,1.5e-10,4.e-7)]):
                u,w,l,j=solve(u,w,t+8*times[k],'row',flat=(kind,risk,np.ones(N),loc,p),eps=9.e-5)
                ar+=j;ev+=l
        else:
            for k in range(10):
                w=sweep(u,w)
                u,w,l,j=solve(u,w,t+.8*(k+1),'schur',flat=(kind,2.e-6*.35**(k//3),T.depth,0.,.20),eps=1.e-4 if k<5 else 2.e-5)
                ar+=j;ev+=l
    finally:engine.fg=base_fg
    cpu=time.process_time()-t
    np.savez(HERE/f'{kind}{seed}.npz',u=u,w=w)
    return dict(cpu=cpu,evals=ev,accepted=ar,e=err(u,w),outside=floor(u))
if __name__=='__main__':
    out=[]
    for seed in [42,8731,5507]:
        for src in ['legacy','outside']:
            fit_data=fit(seed,src);T,a,w,r=common(seed,src)
            r['fit']=fit_data
            for mode in [False,True]:r['pair' if mode else 'single']=paired(T,a,w,mode)
            out.append(r);print(r,flush=True)
            save('control.json',dict(results=out,peak=peak()))
