# SPDX-License-Identifier: Apache-2.0
"""Exact conditional PSD minimization and a fixed-projector lower bound."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from weights92 import *
from receipt92 import load,continuous,cpu_info,states
def run():
    x=Raw()
    x.dual()
    inputs=load()[0]
    for m,n in [(256,12000),(128,10000)]:
        base=HERE/'runs'/f'A1_{m}_{n}'
        z=states.read(base/f's{n:05d}')
        u,w,tie=z['u'],z['w'],z['tie']
        # Any fit at these exact U lies in Q A Q^T. No PSD or grouping constraints are needed.
        q,r,p=la.qr(proj(u).T,mode='economic',pivoting=True,check_finite=False)
        q=q[:,abs(np.diag(r))>1.e-12]
        core=q.T@x.M@q
        lower=1e3*np.linalg.norm(x.M-q@core@q.T)
        del q,core
        a=exact_refit(u,w,x.M,sweeps=12)
        z['w']=a
        folder=base/f's{n+1:05d}'
        states.save(folder,**z)
        rec=continuous(folder,inputs,x,True)
        rec.update(step=n,extra_psd_sweeps=12,fixed_span_mHa=lower,weight_method='exact conditional rank-C PSD, unconstrained normalization, then gap correction')
        assert lower<rec['pre_mHa']+1e-8
        savejson(folder/'cpu.json',rec)
        print(m,lower,rec['pre_mHa'],rec['official'],cpu_info(),flush=True)
if __name__=='__main__':run()
