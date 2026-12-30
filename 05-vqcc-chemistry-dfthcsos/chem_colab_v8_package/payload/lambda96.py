# Colab V8 numerical promotion
# SPDX-License-Identifier: Apache-2.0
"""A fixed-word continuation following a passing solution. Minimize exact normalization under both gates."""
from receipt92 import *
from weights94 import tensor,rotate,matched,unpack,AIM,minimize
from fixed_model96 import FixedAssignment
from fit96 import store
import shutil
def tune(p):
    checkenv()
    p=Path(p).resolve()
    assert p.is_relative_to(HERE)
    z=dict(np.load(p));q=z['angle_words']
    folder=p.parent/'lambda'
    folder.mkdir(exist_ok=True)
    x=Raw(); x.e=z['tree_edges']
    raw=load()
    best=table(p,raw)
    assert best['passes']
    w=z['W'];o=z['H2_I']-w.sum(1)
    records=[]
    for j,(eta,alpha,cut,steps) in enumerate([(1.5e-6,13.,.01986,255),(3.e-6,14.,.01990,270),(5.e-6,18.,.01991,275),(1.2e-5,28.,.01992,270)]):
        model=FixedAssignment(x,dict(z,W=w,H2_I=o+w.sum(1)))
        model.metric(alpha,.0004)
        h=x.base-unpack(o.ravel()@tensor(z['U'].reshape(-1,76),w))
        model.keep=matched(h,model.one)[-1];model.switches=0
        pick=[1.e30,None,None]
        def fg(t):
            val,g=model.evaluate(t,alpha,cut,eta,4.e-6)
            if val<1.e19:
                a,b,c=model.last
                if max(a,b)<.019995 and c<pick[0]:
                    pick[:]=[c,t.copy(),[a,b]]
            return val,g
        sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-14,maxls=38,gtol=1.e-10,maxcor=18))
        if pick[1] is None:continue
        ww,oo,_=model.evaluate(pick[1],output=True)
        ww,oo=rotate(ww,oo,260)
        f=folder/f'joint{j}.npz'
        store(x,q,ww,oo,f)
        rec=table(f,raw)
        assert np.array_equal(q,np.load(f)['angle_words'])
        savejson(f.with_suffix('.cpu.json'),rec)
        records.append(dict(name=f.name,steps=sol.nit,evals=sol.nfev,eta=eta,switches=model.switches,passes=rec['passes'],official=rec['official']))
        print(records[-1],flush=True)
        if rec['passes'] and rec['official']['lambda_eff']<best['official']['lambda_eff']:
            best=rec;w,o=ww,oo
    savejson(folder/'summary.json',dict(source=digest(p),best=best,trials=records,process=cpu_info()))
    # Promote only after a same-grid check and a fresh official evaluation.
    chosen=HERE/best['path']
    if chosen!=p:
        with np.load(chosen) as a:
            assert all(np.array_equal(z[k],a[k]) for k in ('angle_words','tree_edges'))
        shutil.copyfile(p,folder/'before.npz')
        shutil.copyfile(chosen,p)
        verified=table(p,raw)
        assert verified['passes'] and verified['sha256']==best['sha256']
        savejson(p.with_suffix('.cpu.json'),verified)
if __name__=='__main__':tune(sys.argv[1])

