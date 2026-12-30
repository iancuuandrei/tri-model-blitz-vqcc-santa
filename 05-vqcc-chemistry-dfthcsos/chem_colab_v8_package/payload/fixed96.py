# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Continue one smooth eigenvalue assignment through near ties. Always select by the actual assignment."""
from weights94 import *
from receipt92 import cpu_info,checkenv,load,table
def continuation(raw,q,w,o,alpha=16.,eta=4.e-7,cut=.01972,n=245):
    from fixed_model96 import FixedAssignment
    z=dict(U=decode(q[76:],raw.e),W=w,H2_I=o+w.sum(1),tree_edges=raw.e,angle_words=q)
    model=FixedAssignment(raw,z)
    model.metric(alpha,.0004)
    h=raw.base-unpack(o.ravel()@tensor(z['U'],w))
    model.keep=matched(h,model.one)[-1]
    model.switches=0
    best=None
    def fg(t):
        nonlocal best
        value,grad=model.evaluate(t,alpha,cut,eta,8.e-6)
        if hasattr(model,'last'):
            e1,e2,lam=model.last
            merit=max(0.,max(e1,e2)-.01997)*30+e2+.001*max(lam-46.94,0.)
            if best is None or merit<best[0]:best=merit,t.copy(),[e1,e2,lam]
        return value,grad
    opt=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=n,maxls=36,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    wf,of,_=model.evaluate(best[1],output=True)
    wt,ot=rotate(wf,of,iters=130)
    stats=dict(iterations=opt.nit,evals=opt.nfev,stop=str(opt.message),switches=model.switches,actual=best[2])
    return wt,ot,stats
if __name__=='__main__':
    checkenv()
    from surface96 import derive,sweep
    from polish96 import loadq,save_result
    p=HERE/sys.argv[1]
    d=p.parent/('fixed_'+p.stem);d.mkdir(exist_ok=True)
    raw=Raw();raw.dual()
    inp=load()
    q,w,o=loadq(p);raw.e=np.load(p)['tree_edges']
    cfg=json.loads((p.parent/'config.json').read_text())
    spec=cfg['chains']
    derive(q,spec)
    savejson(d/'config.json',cfg)
    for i in range(3):
        q,err=sweep(raw,spec,q,w,o,i)
        w,o,st=continuation(raw,q,w,o,[10.,18.,30.][i],4.e-7,.01968)
        print(st,flush=True)
        rr=save_result(raw,d,'fixed'+str(i),q,w,o,{},inp)
        if rr['passes']:break

