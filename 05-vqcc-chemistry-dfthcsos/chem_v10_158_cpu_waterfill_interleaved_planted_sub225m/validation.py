# SPDX-License-Identifier: Apache-2.0
from summary import *
from grid156 import _gf2_rank
import gc
def validate():
    allchecks={}
    for name in NAMES:
        for cont in (False,True):
            tag=name+('_continuous' if cont else '_7bit')
            results=read('runs/'+tag+'.json');z=source(name,cont)
            info=allchecks[tag]={}
            # Independently recompute from forward-mode tangents after moving edges and changing charts.
            for label in ('water0','mild'):
                order=np.array(results['orders'][label]['order'])
                x,h,proof=reorder(z,order)
                y=x+z['mid']
                exact=schur156(y[76:],z['ed'][order],z['f']['W'])
                delta=np.max(abs(h[76:]-exact))
                assert delta<1e-10
                details=info[label]=dict(max_abs_h=delta,max_relative_l1_h=np.sum(abs(h[76:]-exact))/np.sum(h),grids=[])
                s=h.sum(0)
                for key in ('profile0','dp_hybrid'):
                    for shared in (False,True):
                        val=results['layouts']['P11'][label+'_'+key+('_S' if shared else '_I')]
                        p=np.array(val['p']).ravel()
                        # A distinct implementation using bounded floor/ceil candidates instead of all ticks.
                        H,t=optimal(x,h,p,shared)
                        q=((t+z['mid'])%128).astype('u1')
                        check_planes(q,z['car'],p,shared)
                        err=np.sum(h[:,p>0]*(x[:,p>0]-t[:,p>0])**2)
                        b=(s[p==0].sum()+12*err)/s.sum()
                        assert abs(b-val['hybrid'])<1e-10
                        details['grids'].append(dict(mode=key,shared=shared,hybrid=b,difference=abs(b-val['hybrid'])))
                print(tag,label,delta,g.peak_rss_bytes(),flush=True)
            del z,results;gc.collect()
    g.safe_dump_json('crosschecks.json',allchecks)
if __name__=='__main__':validate()

