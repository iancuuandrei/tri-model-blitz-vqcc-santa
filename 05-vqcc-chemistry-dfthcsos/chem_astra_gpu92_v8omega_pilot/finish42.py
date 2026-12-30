# SPDX-License-Identifier: Apache-2.0
"""Additional matched recovery. Reprice legal positions under both exact residual adjoints."""
from recover92 import *
from codes92 import project85,om,gauge,ct,ptr
def gradient(x,q,w,o,alpha):
    # Packed projector VJP adapted from #85 train85.grad_theta. All arrays FP64.
    u=decode(q,x.e);v=u[N:];r,b,c=w.shape
    y=tensor(v,w)
    h=x.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(h,u[:N])
    adj=np.empty_like(ev);adj[perm]=proj(u[:N])@pack(e)
    gy=pack(e-(U*adj)@U.T)
    z=(w@o[:,:,None]).reshape(-1)
    tmp=(y@y.T)@y-y@x.M
    grad=(4*(w@tmp.reshape(r,c,-1))).reshape(-1,len(I))
    grad+=2*alpha*z[:,None]*gy
    gu=np.empty_like(u);gu[:N]=4*alpha*vals[:,None]*(u[:N]@e)
    for i in range(0,len(v),96):
        sl=slice(i,i+96)
        gu[N:][sl]=2*(unpack(grad[sl])@v[sl,:,None])[:,:,0]
    g,amp=chart_gradient(q,x.e,gu)
    H=bank.curvature(q,x.e,w,vals)
    H[N:]+=alpha*2*step**2*(z[:,None]*amp[N:])**2
    H[:N]*=alpha
    return g*step,H
def local_near(cur,target,h,m):
    lib=ct.CDLL(str(HERE/'local92.dll'))
    n=len(cur);dep=m['depth']
    assert dep==1
    order=np.arange(n,dtype='i4')
    p=np.asarray(m['code']['masks'],'i4')
    cost=np.empty((n,5,64),'f4')
    lib.make_cost(n,1,ptr(target),ptr(h),ptr(cost))
    d=np.ascontiguousarray((cur[:,0]^cur[:,1])&63,'i4')
    for s in range(1,5):lib.optimize(n,1,ptr(cost),ptr(order),ptr(p),ptr(d),s)
    delta=np.stack([np.zeros_like(d),d],1)
    winner=(h[...,None]*(bank.signed(delta[...,None]^np.arange(64))-target[...,None])**2).sum(1).argmin(-1)
    return bank.physical(delta^winner[:,None,:],cur)
def reopen(x,q,w,o,m,alpha,idx):
    head=70-5*m['depth']
    g,H=gradient(x,q,w,o,alpha)
    shape=(len(q),m['depth']+1,5)
    src=q[:,head:].reshape(shape)
    h=np.ascontiguousarray(H[:,head:].reshape(shape))
    t=np.ascontiguousarray((bank.signed(src)-(g[:,head:].reshape(shape)/(2.65*h+1e-20)).clip(-4,4)).clip(-32,31))
    if m['kind']=='local':
        out=local_near(src,t,h,m)
    else:
        p=np.asarray(m['code']['P'],'u1')
        out=project85(src,h,p,m['kind']=='plant',initial=src,target=t,trials=3,seed=192+idx)
    a=src[:,1:]^src[:,:-1];b=out[:,1:]^out[:,:-1]
    result=q.copy()
    result[:,head:]=out.reshape(len(q),-1)
    return result,dict(node_edits=int((src!=out).sum()),delta_edits=(a!=b).sum((0,2)).tolist())
def run(name,count,start=1):
    root=HERE/'runs'/name
    m=json.loads((HERE/'prep'/name/'meta.json').read_text())
    path=root/('deep' if start==1 else f'reopen{start-1}')/'table.npz'
    x=Raw()
    with np.load(path) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    q=om.replant(q,x.e,gauge(len(q)))
    for i in range(start,count+1):
        phase='reopen'+str(i);dest=root/phase
        dest.mkdir()
        t=clock()
        trace=[]
        for j in range(2):
            q,edits=reopen(x,q,w,o,m,.032,i*5+j)
            w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
            q,take=refine(x,q,w,o,m,11,.026 if j==0 else .015)
            w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
            trace.append(dict(**diagnostics(x,q,w,o),edits=edits,accepted=take))
            print(name,i,j,edits,take,trace[-1]['e2_mHa'],flush=True)
            w,o,rec=fit(x,q,w,o,110 if j==0 else 175,.065 if j==0 else .65,(6.0e-7 if j==0 else 1.15e-6) if i>=3 else (1.05e-6 if j==0 else 1.65e-6),.01898 if i>=3 else .01948)
            trace.append(dict(**diagnostics(x,q,w,o),solver=rec))
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_=free_one(h,q[:N],x.e,70-5*m['depth'],16)
        if m['kind']!='plant':q=polish_one_shared(x,q,w,o,14-m['depth'])
        w,o=rotate(w,o,iters=350)
        trace.append(diagnostics(x,q,w,o))
        newfile=dest/'table.npz'
        store(x,q,w,o,newfile)
        proof=prove(q,m,dest)
        info=dict(name=name,mode=phase,trace=trace,proof=proof,source_sha256=digest(path),
                  table_sha256=digest(newfile),stage_wall_s=clock()-t,process=cpu_info())
        savejson(dest/'recovery.json',info)
        subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(newfile)],check=True)
        path=newfile
        if max(trace[-1]['e1_mHa'],trace[-1]['e2_mHa'])<(19.99 if m['depth']==1 else 19.6) and trace[-1]['lambda_eff']<=46.935:break
if __name__=='__main__':
    for name in sys.argv[2:]:run(name,*map(int,sys.argv[1].split(',')))



