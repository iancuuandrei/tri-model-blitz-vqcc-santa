# SPDX-License-Identifier: Apache-2.0
"""Legal integer edits, coupled W/offset optimization, exact gap and symbolic checks."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from weights92 import *
from codes92 import prove
from receipt92 import cpu_info
import gc
def diagnostics(x,q,w,o):
    u=decode(q,x.e)
    y=tensor(u[N:],w)
    delta,h=summary(x,y,w,o,u[:N])
    delta.update(e2_mHa=1000*np.linalg.norm(y.T@y-x.M))
    return delta
def store(x,q,w,o,dest):
    np.savez(dest,brot=np.int64(7),angle_words=q,tree_edges=x.e.astype('<i8'),
        U=decode(q[N:],x.e).reshape(*w.shape[:2],N),W=w,H2_I=o+w.sum(1),
        H1_I=x.fixed['H1_I'],Hsym_lower=x.fixed['Hsym_lower'])
def fit(x,q,w,o,num,alpha,eta,cut):
    z=dict(U=decode(q[N:],x.e),W=w,H2_I=o+w.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z)
    model.metric(alpha,.0004)
    def fg(t):return model.evaluate(t,alpha,cut,eta,8.e-6)
    sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    w,o,_=model.evaluate(sol.x,output=True)
    wt,ot=rotate(w,o,iters=100)
    return wt,ot,dict(iterations=sol.nit,evals=sol.nfev,stop=str(sol.message),alpha=alpha,eta=eta,cut=cut)
def refine(x,q,w,o,meta,rounds,alpha):
    start=14-meta['depth']
    plant=meta['kind']=='plant'
    def ones(q):
        if not plant:return polish_one_shared(x,q,w,o,start)
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_=free_one(h,q[:N],x.e,start*5,4)
        return q
    count=0
    q=ones(q)
    for k in range(rounds):
        q,attempts,n=propose(x,q,w,o,start,None,alpha,anchor=plant,limit=175)
        count+=n
        if k%4==3:q=ones(q)
        if not n:break
    return ones(q),count
def recover(x,name,mode):
    f=HERE/'runs'/name
    m=json.loads((HERE/'prep'/name/'meta.json').read_text())
    folder=f/mode
    folder.mkdir()
    if mode=='primary':
        src=f/'grid.npz'
        assert digest(src)==json.loads((f/'report.json').read_text())['grid_sha256']
        with np.load(src) as z:q,w,o,x.e=z['q'],z['w'],z['o'],z['e']
    elif mode=='sequential':
        src=HERE/'prep'/name/'seed.npz'
        with np.load(src) as z:q,w,o,x.e=z['q'],z['guide'],z['go'],z['e']
    else:
        source={'deep':'primary','extra':'deep','tight':'extra','final':'tight'}[mode]
        src=f/source/'table.npz'
        with np.load(src) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    t0=clock()
    trace=[]
    def record(tag,**kw):
        v=diagnostics(x,q,w,o)
        row=dict(tag=tag,**v,**kw,elapsed_s=clock()-t0,peak_host_bytes=peak_rss())
        trace.append(row)
        print(name,mode,tag,'%.6f %.6f %.9f  %.1fs'%(v['e1_mHa'],v['e2_mHa'],v['lambda_eff'],row['elapsed_s']),flush=True)
        return row
    init=record('initial')
    if mode in ('primary','sequential'):
        store(x,q,w,o,folder/'before.npz')
        num=12
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],edits=free_one(h,q[:N],x.e,70-5*m['depth'],num)
        plan=[(94,.15,2.e-6,9),(104,.34,2.e-6,0)]
    else:
        plan={'deep':[(136,.10,1.3e-6,16),(176,.48,1.9e-6,0)],
            'extra':[(175,.09,1.1e-6,24),(220,.62,1.8e-6,0)],
            'tight':[(240,.22,2.6e-6,18),(250,.78,3.8e-6,0)],
            'final':[(200,.24,1.45e-6,24),(205,.5,1.6e-6,0)]}[mode]
    for num,alpha,eta,rounds in plan:
        w,o,rec=fit(x,q,w,o,num,alpha,eta,.01922 if rounds else .01948)
        record('refit',solver=rec)
        if rounds:
            q,accepted=refine(x,q,w,o,m,rounds,.06 if mode!='tight' else .18)
            record('coordinate',accepted=accepted,rounds=rounds)
    # Additional rotation only changes lambda. It keeps both chemistry errors and gap invariant.
    w,o=rotate(w,o,iters=380)
    record('finish')
    path=folder/'table.npz'
    store(x,q,w,o,path)
    proof=prove(q,m,folder)
    info=dict(name=name,mode=mode,trace=trace,proof=proof,source_sha256=digest(src),table_sha256=digest(path),
              stage_wall_s=clock()-t0,process=cpu_info())
    savejson(folder/'recovery.json',info)
    return path
def main():
    x=Raw()
    mode=sys.argv[1]
    for name in sys.argv[2:]:
        f=recover(x,name,mode)
        gc.collect()
        subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
if __name__=='__main__':main()
