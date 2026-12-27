# SPDX-License-Identifier: Apache-2.0
"""Signed, priced fade and shrink. All evaluations use actual packed float64 errors."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from fit import *
from dual import makeY
from initialize import exact_drop_masks
t.manual_seed(6841)
t.backends.cuda.matmul.allow_tf32=False
def priced(mask,mu,kappa=6.6e-6):
    # The objective in Fit is one quarter of ||E||^2. Scale both prices accordingly.
    mask=gpu(mask)
    def f(u,w,z,y):
        wa=(w.square()+1.e-12).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1.e-12).sqrt()
        term=a+.465*sa
        val=kappa/16*(term.square()-1.465**2*sa.square()).sum()+mu*.25*(mask*w.square()).sum()
        grad=kappa/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)+mu*.5*mask*w
        return val,t.zeros_like(u),grad
    return f
def calc(u,w,M):
    Y=makeY(u,w)
    e=np.linalg.norm(Y.T@Y-M)
    s=np.abs(w.sum(1))
    pen=.25*np.sum((np.abs(w).sum(1)+.465*s)**2-(1.465*s)**2)
    return float(e),float(pen)
def loadvw(path):
    with np.load(path+'.npz',allow_pickle=False) as z:
        return (z['V'],z['W']) if 'V' in z else (z['u'],z['w'])
def savevw(name,u,w,M):
    u=u.astype(float)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    w=w.astype(float)
    err,pen=calc(u,w,M)
    np.savez(name+'.npz',V=u,W=w,err2=err)
    print('EXACT',name,w.shape,err,pen,flush=True)
    Path(name+'.json').write_text(json.dumps(dict(name=name,shape=w.shape,error_2=err,mixed_price_Ha=pen),indent=2))
    return u,w
def cut(u,w,M,B,C,name,relax=1200,each=160,kappa=6.6e-6):
    print('cut',w.shape,'to',B,C,flush=True)
    dropb,dropc=exact_drop_masks(u,w,M,B,C)
    F=Fit(M,w.shape)
    x=asvec(gpu(u),gpu(w))
    mask=(dropb[:,:,None]|dropc[:,None,:]).astype(float)
    for mu in (1.e-4,.001,.012,.14,1.0):
        F.reg=priced(mask,mu,kappa)
        x=train(F,x,steps=each,update=each,hist=10,eps=max(.001,mu*.08),report=each)
    U,W=F.split(x)
    u=cpu(norm(U)).astype(float); w=cpu(W).astype(float)
    u=np.stack([r[~m] for r,m in zip(u,dropb)])
    w=np.stack([wr[~mb][:,~mc] for wr,mb,mc in zip(w,dropb,dropc)])
    print('excision',w.shape,calc(u,w,M),flush=True)
    return relaxfit(u,w,M,name,relax,kappa)
def relaxfit(u,w,M,name,relax,kappa=6.6e-6):
    F=Fit(M,w.shape)
    F.reg=priced(np.zeros_like(w),0.,kappa)
    x=train(F,asvec(gpu(u),gpu(w)),steps=relax,update=160,hist=12,eps=.0007,report=800)
    U,W=F.split(x)
    return savevw(name,cpu(norm(U)),cpu(W),M)
def warm(M):
    u,w=loadvw('boost_9_127_48_pos')
    print('from checkpoint',w.shape,calc(u,w,M),flush=True)
    a,b=cut(u,w,M,111,48,'warm111',2400,220)
    cut(a,b,M,105,48,'warm105',2000,200)
    for c in (47,46,45):
        u,w=cut(u,w,M,127,c,'warm127c'+str(c),1100,140)
if __name__=='__main__':
    print('GPU',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    warm(np.load('reference.npz')['v'])
