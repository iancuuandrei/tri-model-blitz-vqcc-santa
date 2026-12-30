# SPDX-License-Identifier: Apache-2.0
"""CPU-only, continuous Y simulations for estimating recovery pressure. No submission generated."""
from recovery95 import *
from coset95 import relax
def run():
    checkenv();x=Raw();x.dual()
    z=states.read(SOURCE);assert states.digest(SOURCE/'state.json')==PIN
    u,w,e0,tie=(z[k] for k in ('u','w','edges','tie'))
    y=tensor(u,w);o,_=x.offsets(y,w)
    w,o=gap_retract(x,y,w,o);y=tensor(u,w)
    h=x.base-unpack(o.ravel()@y)
    print('start',1000*np.linalg.norm(y.T@y-x.M),flush=True)
    out={}
    for name in ('S1_r8_12_fb2','S7_r8_9','S3_r6_14_planted','S2_r8_14_planted','S8_r7_11'):
        cfg=json.loads((HERE/'layouts95.json').read_text())[name]
        C=chosen(max(cfg['widths']));cfg['checks']=C
        e=x.e=e0[cfg['perm']]
        th=chart(angles(u[:4],e),e,76)[0]
        lock=Lock(cfg['widths'],cfg['plant'],2041,C)
        h2=(u[:4]*u[:4])@splitmass(e).T
        for ii in np.argsort(-h2.ravel()):
            i,j=divmod(int(ii),75)
            th[i,j]=choose(lock,76+i,j,th[i],h2[i])*STEP
        q2=words(th)
        out[name]={}
        for n in (15,2,0):
            t0=clock()
            patch=ablation(cfg,n)
            flex=Flexible(cfg['widths'],cfg['plant'],C,patch)
            q,info=refit1(x,h,q2,cfg,patch,fast=False)
            q,probes=relax(h,q,e,flex,rounds=7)
            flex.relaxed.check(q[:32],0)
            flex.normal.check(np.vstack([q[32:],q2]),32)
            za=dict(U=u,W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=q)
            model=Coupled(x,za);model.metric(.30,.0004)
            sol=minimize(lambda a:model.evaluate(a,.30,.0195,9e-7,8.e-6),model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=175,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
            ww,oo,after=model.evaluate(sol.x,output=True)
            out[name][n]=dict(initial=info,probes=probes,after=after)
            print(name,n,info['selected'],probes[-1]['after'],after,clock()-t0,peak_rss(),flush=True)
            savejson(HERE/'pilot95.json',dict(note='One-body simulation on continuous #83 Y with first four 2-body rows rounded in the lock only. No physical two-body table.',records=out,process=cpu_info()))
if __name__=='__main__':run()
