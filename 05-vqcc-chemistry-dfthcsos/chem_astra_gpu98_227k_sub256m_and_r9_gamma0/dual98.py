# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Two active error penalties for fixed-word normalization descent."""
from receipt92 import *
from weights94 import tensor,rotate,matched,unpack,AIM,minimize
from fit96 import store
from flex98 import Flex
def refine(arm):
    checkenv()
    p=HERE/'arms'/arm
    f=p/'lambda'
    refpath=f/'summary.json'
    prev=json.loads(refpath.read_text())
    assert prev['source']==digest(p/'result.npz')
    assert not (f/'original.json').exists()
    savejson(f/'original.json',prev)
    best=prev['best'];trials=[]
    z=dict(np.load(p/'unscaled.npz'));q=z['angle_words']
    assert all(np.array_equal(z[k],np.load(p/'result.npz')[k]) for k in ('angle_words','tree_edges'))
    x=Raw();x.e=z['tree_edges'];inputs=load()
    w=z['W'];o=z['H2_I']-w.sum(1)
    for j,(eta,alpha,cut,weight2,cap,steps) in enumerate([(6.e-6,40.,.01986,25.,.019915,330),(2.6e-5,90.,.01991,60.,.01994,360),(8.e-6,72.,.019925,40.,.01994,360)]):
        model=Flex(x,dict(z,W=w,H2_I=o+w.sum(1)))
        model.metric(alpha,.0004)
        h=x.base-unpack(o.ravel()@tensor(z['U'].reshape(-1,76),w))
        model.keep=matched(h,model.one)[-1];model.switches=0
        model.strength=weight2;model.cap=cap
        pick=[1.e30,None,None]
        def fg(t):
            val,g=model.evaluate(t,alpha,cut,eta,2.e-6)
            if val<1.e19:
                a,b,c=model.last
                if max(a,b)<.019997 and c<pick[0]:pick[:]=[c,t.copy(),[a,b]]
            return val,g
        sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-15,maxls=38,gtol=1.e-10,maxcor=20))
        if pick[1] is not None:
            ww,oo,_=model.evaluate(pick[1],output=True)
            ww,oo=rotate(ww,oo,525)
            target=f/f'margin{j}.npz'
            store(x,q,ww,oo,target)
            rec=table(target,inputs)
            assert all(np.array_equal(z[k],np.load(target)[k]) for k in ('angle_words','tree_edges'))
            savejson(target.with_suffix('.cpu.json'),rec)
            trials.append(dict(name=target.name,steps=sol.nit,evals=sol.nfev,eta=eta,cut=cut,cap=cap,alpha=alpha,weight2=weight2,switches=model.switches,passes=rec['passes'],official=rec['official']))
            print(trials[-1],flush=True)
            if rec['passes'] and rec['official']['lambda_eff']<best['official']['lambda_eff']:best=rec
        parent=dict(np.load(HERE/best['path']))
        w=parent['W'];o=parent['H2_I']-w.sum(1)
    savejson(refpath,dict(prev,best=best,additional=trials,original_sha256=digest(f/'original.json')))
    print('settled',arm,best['path'],best['official'])
if __name__=='__main__':refine(sys.argv[1])
