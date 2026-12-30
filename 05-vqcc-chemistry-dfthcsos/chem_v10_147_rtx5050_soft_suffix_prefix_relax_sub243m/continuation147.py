# SPDX-License-Identifier: Apache-2.0
"""FP64 CPU continuation during GPU contention. Preserve all earlier endpoints in the 7-bit chart."""
import guard140
from common import *
from table import audit,export
import math142 as alg,coupled as co,recover as re
from schur_fast import schur_numpy
from shared_residue import parity
from scipy.optimize import minimize
os.environ['TITAN_OUTPUT']=str(ROOT/'runs_cpu')
def read(p):return json.loads(Path(p).read_text())
def transform(th,ed):
    v=np.zeros((len(th),76)); v[:,0]=1
    amp=np.empty_like(th)
    c=np.cos(th);s=np.sin(th)
    for k,(i,j) in enumerate(ed):
        amp[:,k]=v[:,i];v[:,j]=s[:,k]*amp[:,k];v[:,i]=c[:,k]*amp[:,k]
    return v,amp
def schur(q,e,w,u,amp):
    parts=[]
    for group in range(len(w)):
        ix=slice(group*127,group*127+127)
        th=q[ix].astype(float)*co.STEP
        a=np.tile(np.eye(76),(127,1,1));d=np.empty((127,75,76))
        for k in range(74,-1,-1):
            p,c=e[k];cs=np.cos(th[:,k,None]);sn=np.sin(th[:,k,None])
            d[:,k]=cs*a[:,c]-sn*a[:,p]
            a[:,p]=cs*a[:,p]+sn*a[:,c]
        parts.append(schur_numpy(u[ix],w[group],d*amp[ix,:,None],block=12))
    return np.vstack(parts).clip(0)
def obj(th,w,M,e,do_grad=True):
    u,amp=transform(th,e)
    r,b,c=w.shape
    p=np.empty((r,b,D))
    for j in range(r):p[j]=co.proj(u[j*b:(j+1)*b])
    y=(w.transpose(0,2,1)@p).reshape(-1,D)
    yy=y@y.T;ym=y@M
    val=.25*((yy*yy).sum()-2*(ym*y).sum())
    gy=(yy@y-ym).reshape(r,c,D)
    gw=p@gy.transpose(0,2,1)
    gu=np.empty_like(u)
    for i in range(r):
        sl=slice(i*b,(i+1)*b)
        gu[sl]=2*(co.unpack(w[i]@gy[i])@u[sl,:,None])[:,:,0]
    g,_=co.chart_gradient(th/co.STEP,e,gu)
    soft=np.sqrt(w*w+1e-8)
    norm=soft.sum(1);mass=w.sum(1)
    gw+=1.5e-7*(norm[:,None,:]*w/soft-mass[:,None,:])
    val+=.75e-7*((norm+mass)*(norm-mass)).sum()
    return val,g,gw,u,amp
def init(q,e,w,o,raw,M):
    _,g,_,u,amp=obj(q[76:].astype(float)*co.STEP,w,M,e)
    y=co.tensor(u,w);Y=y.reshape(len(w),w.shape[2],-1)
    H=raw.base-co.unpack(o.ravel()@y)
    V=co.decode(q[:76],e);er,ev,U,vals,order=co.matched(H,V)
    g1,amp1=co.chart_gradient(q[:76],e,2*vals[:,None]*(V@er))
    h=.5*((w@(Y@Y.transpose(0,2,1)))*w).sum(-1).reshape(-1,1)*amp**2
    h+=.125*schur(q[76:],e,w,u,amp)
    return np.vstack([2*g1,g])/co.STEP,np.maximum(np.vstack([2*(amp1*vals[:,None])**2,h]),1.e-24)
def relax(q,e,w,M,locked,h):
    mid=parity(q[76:]).astype(float)*64
    th=(mid+(q[76:].astype(float)-mid+64)%128-64)*co.STEP
    active=np.tile(~locked,(len(th),1)); original=th.copy()
    num=int(active.sum()); n=th.size
    for stage in range(6):
        u,amp=transform(th,e);U=u.reshape(*w.shape[:2],76)
        K=(U@U.transpose(0,2,1))**2;G=w.transpose(0,2,1)@K@w
        a,L=np.linalg.eigh(K);b,R=np.linalg.eigh(G)
        wscale=(a.clip(0)[:,:,None]*b.clip(0)[:,None,:]+.00065)**(-.5)
        mass=(w*(w@G)).sum(-1).reshape(-1,1)*amp**2
        scale=active*np.sqrt(.5/np.maximum(mass,1e-8*mass.max()))
        def unpack(delta):
            dth=delta[:n].reshape(th.shape);dw=delta[n:].reshape(w.shape)
            return th+scale*dth,w+L@(wscale*dw)@R.transpose(0,2,1)
        def fun(delta):
            a1,w1=unpack(delta)
            loss,g,gw,_,_=obj(a1,w1,M,e)
            return loss,np.r_[(g*scale).ravel(),((L.transpose(0,2,1)@gw@R)*wscale).ravel()]
        start=clock()
        sol=minimize(fun,np.zeros(n+w.size),method='L-BFGS-B',jac=True,options=dict(maxiter=14 if not stage else 7,maxcor=8,maxls=15,ftol=1.e-15,gtol=1.e-10))
        th,w=unpack(sol.x)
        v=np.clip(th/co.STEP,mid-32,mid+31)
        priority=np.where(active,h*(1.025-2*abs(v-np.rint(v))).clip(.005)**.67,-1.)
        k=int(active.sum())-round(num*(1-(stage+1)/6)**1.35)
        idx=np.argpartition(priority.ravel(),-k)[-k:]
        active.ravel()[idx]=False
        th=np.where(active,v,np.rint(v))*co.STEP
        assert np.allclose(th[:,locked],original[:,locked],rtol=0,atol=1.e-13)
        print('lock',stage,sol.nit,sol.nfev,clock()-start,guard140.peak_rss_bytes(),flush=True)
    assert not active.any()
    return co.words(th),w
def run(tag,j,seed):
    src=ROOT/'exports'/(tag+'.npz'); z=dict(np.load(src));old=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);M=raw.M+raw.tilt*np.outer(raw.d,raw.d)
    parent=read(ROOT/'receipts'/(tag+'.wave.json'))
    assert sha(src)==parent['sha256'] and parent['best']['passed'] and min(map(int,parent['layout']))==j+1
    layout={**parent['layout'],str(j):['trellis',22,15]}
    g,h=init(old,e,w,o,raw,M)
    q=alg.project_trellis_r2l(old,g,h,parity(old)[:,:5],j,22,'prev_only',seed)
    assert np.array_equal(old[:,j*5:],q[:,j*5:]) and np.array_equal(old[:,:(j-1)*5],q[:,:(j-1)*5])
    locked=np.arange(75)>=(j-1)*5;fixed=q[:,locked].copy()
    ranks=audit(q)['M16']
    def inv():
        assert np.array_equal(q[:,locked],fixed) and np.array_equal(parity(q),parity(old))
        assert audit(q)['M16'][j:]==ranks[j:]
        for k,(_,m,L) in layout.items():
            b=int(k);assert ranks[b]<=m and len(alg.contract_general(q[:,5*b-5:5*b]^q[:,5*b:5*b+5])[4])<=L
    inv()
    initm=re.screen(raw,q,e,w,o)
    print('projection',initm,guard140.peak_rss_bytes(),flush=True)
    if w.shape[-1]==37 and j==8:
        rec=read(ROOT/'receipts/extra37b8.screen.json')
        orig=next(d['metrics'] for d in rec if d['seed']==seed and d['spec'][1]==22)
        assert abs(initm['e1_mHa']-orig['e1_mHa'])<1.e-7 and abs(initm['e2_mHa']-orig['e2_mHa'])<1.e-7
    y0=co.tensor(z['U'],w)
    q[76:],w=relax(q,e,w,M,locked,h[76:]);inv()
    u=co.decode(q[76:],e)
    w=co.exact_refit(u,w,M,5);inv()
    y=co.tensor(u,w)
    z0=o.ravel();o=(z0+np.linalg.solve(y@y.T+np.eye(len(y))*.0003,y@(z0@y0-z0@y))).reshape(o.shape)
    w,o=co.gap_retract(raw,y,w,o);inv()
    key=f'cpuPrefix{w.shape[-1]}b{j}m22s{seed}'
    hist=[];best=(1e6,1e6)
    for i,alpha in enumerate([12.,12.,32.]):
        y=co.tensor(u,w);H=raw.base-co.unpack(o.ravel()@y)
        q[:76],rows,_=co.polish_one(H,q[:76],e,rounds=7,protected=locked);inv()
        o=co.absorb_one(raw,y,w,o,rows,cut=.01964);w,o=co.gap_retract(raw,y,w,o)
        w,o,st=co.fit(raw,q,w,o,195,alpha,[5.e-7,1.3e-7,4.e-8][i],.01983);inv()
        metrics=re.screen(raw,q,e,w,o);merit=(max(metrics['e1_mHa'],metrics['e2_mHa']),metrics['lambda_eff'])
        print(key,i,metrics,guard140.peak_rss_bytes(),flush=True)
        hist.append(dict(metrics=metrics,details=st))
        if merit<best:
            best=merit;path=export(key,q,e,w,o,'exports')
            save(ROOT/'receipts'/(key+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(path),tag=key,layout=layout,rank=audit(q)['M16'],locked_sha=hashlib.sha256(fixed.tobytes()).hexdigest(),best=dict(metrics=metrics,passed=best[0]<=20),steps=hist,trial=dict(mode='prev_only',backend='NumPy CPU',seed=seed,metrics=initm)))
        if best[0]<20 or (i>0 and metrics['e2_mHa']>21.5):break
clock=time.monotonic
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
