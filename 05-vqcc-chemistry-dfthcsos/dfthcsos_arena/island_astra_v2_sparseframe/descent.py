"""Quantized integer search. Each accepted step is checked on the actual 2926² target."""
import time, json
from pathlib import Path
import numpy as np
from mathframe import (N,D,unit,reference,sample,decode,encode,adjoint,project,unpack,
                       gram_error,metric,one_descent,rotate_project)

def loss_grad(t,u,w):
    r,b,c=w.shape
    p=project(u)
    y=w.swapaxes(1,2)@p
    # Keep the active singular columns and treat all padded columns as exact zero.
    x=y.reshape(-1,D)
    f=x.T@x-t
    return float(np.sqrt(np.sum(f*f,dtype=np.float64))),p,y,f

def gradient(f,p,y,w,u,weights=False):
    r,b,c=w.shape
    v=u.reshape(-1,N)
    fy=(y.reshape(-1,D)@f).reshape(r,c,D)
    db=(w@fy).reshape(-1,D)
    grad=np.empty_like(v)
    for k in range(0,len(v),192):
        sl=slice(k,k+192)
        grad[sl]=(unpack(db[sl])@v[sl,:,None])[:,:,0]
    bg=w@(y@y.swapaxes(1,2))
    h=np.sum(w*bg,axis=2).ravel()
    if not weights: return grad,h,None
    return grad,h,p@fy.swapaxes(1,2)

def word_opt(t,z,tree,bits,w,sweeps,seed=822,log=None,cap=None):
    rng=np.random.default_rng(seed)
    dtype=np.float32
    t=t.astype(dtype,copy=False)
    w=w.astype(dtype,copy=False)
    best=np.inf
    s0=time.time(); hist=[]; pts=[]; rate=.052
    current=z.copy(); old=current.copy()
    for iteration in range(sweeps+1):
        dec=decode(current,tree,bits).reshape(*w.shape[:2],N).astype(dtype)
        val,p,y,f=loss_grad(t,dec,w)
        moved=int(np.count_nonzero(current-old))
        record=dict(step=iteration,error_2=val,moves=moved,rate=rate)
        hist.append(record)
        if iteration<5 or iteration%5==0 or iteration==sweeps:
            print('bits',bits,'step',iteration,'err',round(val,9),'moves',moved,'sec',round(time.time()-s0,2))
        if val<best:
            best=val; old=current.copy()
            if log and (iteration%5==0 or iteration==sweeps):
                np.savez(log,words=old,errors=[x["error_2"] for x in hist],bits=bits)
            if iteration>=sweeps or (cap is not None and best<=cap): break
            grad,scale,_=gradient(f,p,y,w,dec)
            g,d=adjoint(old,tree,bits,dec,grad)
            # d||F||²/dz = 8*g. Main diagonal of its Hessian is 8*scale*d.
            proposal=np.rint(-g/(np.maximum(d,1e-11)*np.maximum(1e-18,scale[:,None])))
            proposal=proposal.clip(-1,1).astype(np.int32)
            rate=min(.078,rate*1.022)
        else:
            rate=max(rate*.59,.009)
        current=old+proposal*(rng.random(old.shape)<rate)
        current=np.clip(current,0,(1<<(bits-1))-1)
    return old,hist

def trial(t,h0,g0,u,w,o,tree,bits,sweeps):
    z0=encode(u,tree,bits)
    z,hist=word_opt(t,z0,tree,bits,w,sweeps,log=f'angles{bits}.npz')
    dec=decode(z,tree,bits).reshape(u.shape)
    m,h,d,q=metric(h0,g0,dec,w,o)
    _,one=one_descent(h,d,q,tree,bits,4)
    err_final=gram_error(t,dec,w)
    print('full',bits,err_final,m,one)
    np.savez(f'angles{bits}.npz',words=z,errors=[r['error_2'] for r in hist],bits=bits)
    return dict(bits=bits,steps=hist,initial_error2_float32=hist[0]['error_2'],error_2=err_final,**m,**one)

def main():
    t,h,g=reference()
    u,w,o,tree=sample()
    w,o=rotate_project(u,w,o,34)
    hist=[]
    for bits,steps in [(7,6),(8,12),(9,85),(10,95)]:
        result=trial(t,h,g,u,w,o,tree,bits,steps)
        hist.append(result)
        Path('quantized.json').write_text(json.dumps(hist,indent=2)+'\n')

if __name__=='__main__':main()
