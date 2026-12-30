# SPDX-License-Identifier: Apache-2.0
# Coupled fixed-word search, based on the Apache-2.0 #141 blocked formulation.
from run161 import *
import kernels161 as co
import gc, time, io, zipfile
from types import SimpleNamespace
from dataclasses import replace
from scipy.optimize import minimize
I,J,SC=co.I,co.J,co.SC
print(limit.check())
tic=time.monotonic()
with np.load(source) as arr:
    tab=dict(arr)
q,edges,w0=map(tab.get,('angle_words','tree_edges','W'))
x=v.load_inputs(source)
print('read FCIDUMP',time.monotonic()-tic,limit.check())
ref=x.ref
u=co.dm.reconstruct_u_vectors(q.astype(float)/64,edges)
print('U deviation',abs(u[76:]-tab['U'].reshape(-1,76)).max())
r,b,c=w0.shape
P=np.empty((r,b,len(I)))
for a in range(r):P[a]=co.proj(u[76+a*b:76+(a+1)*b])
Y=(w0.transpose(0,2,1)@P).reshape(-1,len(I))
lin=np.zeros((r,b,b))
sq=0.
S=co.pack(x.S)
E=co.pack(np.eye(76))
for i in range(0,len(I),128):
    ix=slice(i,i+128)
    block=Y[:,ix].T@Y
    block-=ref['tei'][I[ix,None],J[ix,None],I[None,:],J[None,:]]*SC[ix,None]*SC[None,:]
    block-=.5*(S[ix,None]*E[None,:]+E[ix,None]*S[None,:])
    sq+=np.vdot(block,block)
    lin+=P[:,:,ix]@(block@P.reshape(r*b,-1).T).reshape(len(block),r,b).transpose(1,0,2)
del Y,block
m=object.__new__(co.Coupled)
m.raw=SimpleNamespace(base=ref['h1_thc']-.5*ref['electrons']*x.S+x.beta_1*np.eye(76),g0=x.energy_upper-ref['ecore']+ref['electrons']*x.beta_1)
m.vs=P.reshape(-1,len(I))
m.one=u[:76];m.p1=co.proj(m.one)
K=(m.vs@m.vs.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
m.f=SimpleNamespace(k=K,lin=lin,e02=sq,g0=w0@w0.transpose(0,2,1))
m.ker=K[np.arange(r),np.arange(r)]
m.r,m.b,m.c=w0.shape
m.x0=np.zeros(w0.size+x.W.size)
def center(w,o,alpha,damp):
    m.w0=w;m.o=o
    m.K=w.transpose(0,2,1)@m.ker@w
    m.metric(alpha,damp)
def state(w,o):
    h=m.raw.base-co.unpack(((w@o[:,:,None])[:,:,0]).ravel()@m.vs)
    err,ev,*_=co.matched(h,m.one)
    d=w@w.transpose(0,2,1)-m.f.g0
    cov=(K@d[None]@K.transpose(0,1,3,2)).sum(1)
    gap=m.raw.g0+abs(ev).sum()-ev.sum()+.5*np.vdot(o,o)
    lam=abs(ev).sum()+co.dm.lambda_h2(w,o)
    return dict(e1=1e3*np.linalg.norm(err),e2=1e3*np.sqrt(sq+np.sum((2*lin+cov)*d)),gap=gap,lam=np.sqrt(gap*(2*lam-gap)))
orig=state(w0,x.W)
print('original',orig,limit.check(),time.monotonic()-tic)
assert abs(orig['e2']-19.99883301367)<1e-7 and abs(orig['lam']-47.0911464917)<1e-7
history=[]
best=orig['lam'];chosen=None
def record(label,w,o,**meta):
    global best,chosen
    st=state(w,o)
    print(label,st,time.monotonic()-tic,limit.check(),flush=True)
    history.append(dict(label=label,**meta,**st))
    g.safe_dump_json('logs/balance.json',history)
    if max(st['e1'],st['e2'])<=19.994999 and st['gap']>=3.914904 and st['lam']<best:
        best=st['lam'];chosen=w.copy(),o.copy(),label
w,o=w0,x.W
for j,(eta,alpha,cut,it,damp) in enumerate([(1.4e-7,40,.019989,380,.00002),(1.4e-7,40,.019989,460,.000006),(1.4e-7,40,.019989,520,.000002),(1.25e-7,40,.019989,450,.000003),(1.26e-7,40,.019989,330,.000004),(1.26e-7,40,.019989,390,.000002)]):
    co.AIM=3.92105 if not j else max(3.91490401,co.AIM+(state(w,o)['e2']-19.99490)*1.06)
    center(w,o,alpha,damp)
    sol=minimize(lambda z:m.evaluate(z,alpha,cut,eta,1.e-6),m.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxls=24,maxcor=14,ftol=1.e-15,gtol=1.e-10))
    w,o,_=m.evaluate(sol.x,output=True)
    print('pre-rotation',state(w,o),flush=True)
    w,o=co.rotate(w,o,n=125)
    record(f'fit{j}',w,o,it=sol.nit,eta=eta,alpha=alpha,cut=cut,damp=damp)
    # Restore the residual threshold along the gap-preserving, fully rematched segment.
    if state(w,o)['e2']<19.9955:
        center(w,o,alpha,damp)
        save=co.AIM
        for amt in [.000005,.00002,.00004,.00008,.00016,.00032]:
            co.AIM=save+amt
            wt,ot,_=m.evaluate(m.x0,output=True)
            test=state(wt,ot)
            if test['e2']<19.995:
                record(f'fit{j}_adjust',wt,ot,dgap=amt)
                break
        co.AIM=save
    del sol
if chosen:
    w,o,label=chosen
    data={**tab,'W':w,'H2_I':o+w.sum(1)}
    for k in tab:
        if k not in ('W','H2_I'):assert data[k].tobytes()==tab[k].tobytes()
    p=Path('inputs/polished.npz')
    mem=io.BytesIO()
    np.savez(mem,**data)
    with np.load(io.BytesIO(mem.getvalue())) as z:
        pp=dict(z)
    ww,oo,ss,bb=v.native_inputs(pp)
    mm=v.evaluate_words(replace(x,params=pp,w=ww,W=oo,S=ss,beta_1=bb),pp['angle_words'],pp['tree_edges'],7)
    print('official polish',mm)
    if v.passes_accuracy(mm) and mm['lambda_eff']<orig['lam'] and max(mm['error_1'],mm['error_2'])<=.019995 and mm['E_gap']>=3.914904:
        p.write_bytes(mem.getvalue())
        g.safe_dump_json('verify_logs/raw_polished.json',dict(**mm,label=label,PASS=True,sha256=g.sha256_file(p)))
print('selected',best,limit.check())



