# SPDX-License-Identifier: Apache-2.0
"""Fixed-word continuation on a known eigenvalue assignment. Retain the best actual gate margin."""
from branch147 import *
from fixed_model96 import FixedAssignment
from scipy.optimize import minimize
def run(tag,key):
    src=ROOT/'exports'/(tag+'.npz'); z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);old=q.copy()
    parent=json.loads((ROOT/'receipts'/(tag+'.wave.json')).read_text())
    assert sha(src)==parent['sha256']
    r=audit(q)['M16'];hist=[];best=(1e6,1e6)
    for i,(alpha,cut) in enumerate([(12.,.019966),(18.,.01994),(34.,.01992)]):
        model=FixedAssignment(raw,dict(U=z['U'],W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=q))
        model.metric(alpha,.0004)
        H=raw.base-co.unpack(o.ravel()@co.tensor(z['U'],w))
        model.keep=co.matched(H,model.one)[-1];model.switches=0
        beststep=None
        def fg(t):
            nonlocal beststep
            f,g=model.evaluate(t,alpha,cut,1.e-8,8.e-6)
            if f<1e18:
                e1,e2,lam=model.last
                metric=(max(e1,e2),lam)
                if beststep is None or metric<beststep[0]:beststep=(metric,t.copy())
            return f,g
        sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=260,maxls=38,maxcor=14,ftol=1.e-15,gtol=1.e-10))
        w,o,_=model.evaluate(beststep[1],output=True)
        assert np.array_equal(old,q) and r==audit(q)['M16']
        m=re.screen(raw,q,e,w,o);merit=(max(m['e1_mHa'],m['e2_mHa']),m['lambda_eff'])
        hist.append(dict(metrics=m,iterations=sol.nit,switches=model.switches))
        print(key,i,m,guard140.peak_rss_bytes(),flush=True)
        if merit<best:
            best=merit;path=export(key,q,e,w,o,'exports')
            save(ROOT/'receipts'/(key+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(path),tag=key,layout=parent['layout'],rank=r,best=dict(metrics=m,passed=best[0]<=20),steps=hist,trial=dict(mode='branch',frozen_words=True)))
        if best[0]<19.998:break
if __name__=='__main__':run(*sys.argv[1:])
