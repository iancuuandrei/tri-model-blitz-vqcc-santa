# SPDX-License-Identifier: Apache-2.0
# CPU fixed-word continuation using #113's coupled objective with a blocked residual.
from wave141 import *
from scipy.optimize import minimize
import lambda_floor_polish as lf
from types import SimpleNamespace
co=f.co
def model_for(t):
    q,e,w,o=t
    u=co.decode(q[76:],e)
    r,b,c=w.shape
    p=co.proj(u).reshape(r,b,-1)
    y=(w.transpose(0,2,1)@p).reshape(r*c,-1)
    lin=np.zeros((r,b,b))
    sq=0.
    for i in range(0,len(f.I),192):
        ix=slice(i,i+192)
        block=y[:,ix].T@y-f.M_MMAP[ix]
        sq+=np.vdot(block,block)
        lin+=p[:,:,ix]@(block@p.reshape(r*b,-1).T).reshape(len(block),r,b).transpose(1,0,2)
    del y,block
    P=p.reshape(r*b,-1)
    k=(P@P.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    m=object.__new__(co.Coupled)
    m.raw=f.RAW_CTX
    m.f=SimpleNamespace(w0=w,o=o,r=r,b=b,u=u,k=k,lin=lin,e02=sq,g0=w@w.transpose(0,2,1))
    m.w0=w;m.o=o;m.r,m.b,m.c=w.shape
    m.vs=P;m.one=co.decode(q[:76],e);m.p1=co.proj(m.one);m.grid=q
    m.ker=k[np.arange(r),np.arange(r)];m.K=w.transpose(0,2,1)@m.ker@w
    m.x0=np.zeros(w.size+o.size)
    return m
def optimize(t,it=170,eta=1e-5,alpha=25.,cut=.01994,gap=3.9149005,damp=.0004):
    original=co.AIM
    co.AIM=gap
    try:
        m=model_for(t)
        m.metric(alpha,damp)
        def fg(x):
            return m.evaluate(x,alpha,cut,eta,2.e-6)
        start=m.evaluate(m.x0,output=True)[2]
        print('optimizer',start,eta,cut,flush=True)
        sol=minimize(fg,m.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxls=24,maxcor=14,ftol=3e-15,gtol=1.e-10))
        w,o,st=m.evaluate(sol.x,output=True)
        print('fit',st,sol.nit,sol.nfev,flush=True)
        w,o=co.rotate(w,o,iters=100)
        return (*t[:2],w,o),dict(start=start,finish=st,it=sol.nit,eta=eta,alpha=alpha,cut=cut,gap=gap)
    finally:co.AIM=original
def lines(t,u,limit=.01999995):
    # Interpolate then restore the target gap without perturbing h1.
    q,e,w,o=t
    a,b=u[2:]
    v=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    one=co.decode(q[:76],e)
    original=co.AIM
    co.AIM=3.9149005
    def trial(s):
        x=w+s*(a-w);z=o+s*(b-o)
        y=f.factors(v,x)
        x,z=co.gap_retract(f.RAW_CTX,y,x,z)
        return (q,e,x,z)
    try:
        lo,hi=0.,1.
        best=t
        for i in range(12):
            frac=1 if i==0 else .5*(lo+hi)
            tt=trial(frac)
            v0=f.eval_exact_lowmem(*tt)
            if max(v0['e1_mHa'],v0['e2_mHa'])<=1000*limit:
                best=tt;lo=frac
                if lo==1:break
            else:hi=frac
        return best,lo
    finally:co.AIM=original
def main():
    import wave141 as wave
    wave.start=time.monotonic();wave.inp=rawinit();wave.jfile='fixed.json'
    t=load(cases['134'])
    best=f.eval_exact_lowmem(*t)['lambda_eff']
    winner='134'
    rows=[]
    def record(label,u,info):
        nonlocal t,best,winner
        success=log(label,u,rows,dict(parent=winner,**info))
        m=rows[-1]['official']
        if success and m['lambda_eff']<best:
            t=load(root/'tables'/(label+'.npz'));best=m['lambda_eff'];winner=label
    q,e,w,o=t
    u=co.decode(q,e)
    v=u[76:].reshape(*w.shape[:2],76)
    # First get a guaranteed inexpensive incumbent on fixed words.
    w1,o1=lf.rotate(w,o,n=85)
    record('rot134',(q,e,w1,o1),dict(kind='orthogonal-copy'))
    o2,meta=lf.tangent_table(v,t[2],t[3],u[:76],steps=55,one_limit=19.997)
    record('tan134',(q,e,t[2],o2),dict(kind='offset-tangent',meta=meta))
    for j,(eta,cut,alpha,it) in enumerate([(6.e-6,.01994,30,190),(1.6e-5,.01994,35,245),(3.e-5,.01995,48,210),(1.e-5,.01996,50,235),(1.95e-5,.01997,50,245)]):
        tt,info=optimize(t,it,eta,alpha,cut)
        mm=f.eval_exact_lowmem(*tt)
        if max(mm['e1_mHa'],mm['e2_mHa'])>19.99995:
            tt,info['fraction']=lines(t,tt)
        w1,o1=lf.rotate(tt[2],tt[3],n=85)
        record('fit134_%d'%j,(q,e,w1,o1),dict(kind='coupled',fit=info))
    print('BEST',winner,best,best*405*13633,flush=True)
if __name__=='__main__':main()
