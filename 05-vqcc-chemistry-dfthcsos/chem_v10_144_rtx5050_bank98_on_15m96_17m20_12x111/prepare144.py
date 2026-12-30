# SPDX-License-Identifier: Apache-2.0
import os,sys
from working_set import limit_rss,peak_rss
limit_rss(223)
from receipt92 import *
from orientation import frame,pure,planted_shift
from physics import proj
def main():
    inputs=load()
    src=HERE.parent/'chem_v10_a100_overnight'
    out={}
    for s in ['11_127_35','11_127_37','12_111_35']:
        choices=[src/'job04c_winners'/s/'candidate.npz']
        extra=src/'job04d_winners'/s/'base_car5.npz'
        if s.startswith('12') and extra.is_file():choices.append(extra)
        rows=[]
        for p in choices:
            a=table(p,inputs)
            print(p,a['official'],flush=True)
            z=dict(np.load(p,allow_pickle=False));q=z['angle_words'];e=z['tree_edges']
            assert tuple(map(int,s.split('_')))==z['W'].shape
            new,d,sign=frame(q,e,planted_shift(len(q))); pure(new)
            oldU=decode(q,e);U=decode(new,e)
            err=float(np.abs(U-oldU*sign[:,None]).max())
            assert err<1e-12
            dest=HERE/'bases'/s/p.parent.parent.name
            dest.mkdir(exist_ok=True,parents=True)
            z.update(angle_words=new,U=U[76:].reshape(z['U'].shape))
            np.savez(dest/'base.npz',**z)
            b=table(dest/'base.npz',inputs)
            metrics={k:float(b['official'][k]-a['official'][k]) for k in ('error_1','error_2','lambda_eff','E_gap')}
            assert all(abs(v)<1e-12 for v in metrics.values()),metrics
            rank=int(np.linalg.matrix_rank((planted_shift(len(q))[::16,:5]>>6).astype(float)))
            assert rank==5
            rows.append(dict(source=a,base=b,rank=rank,banks=(len(q)+15)//16,original_carrier_bits=int(((q>>6)^((q>>5)&1)).sum()),signed_vector_error=err,metric_deltas=metrics))
        best=min(rows,key=lambda a:a['base']['official']['error_2'])
        out[s]=dict(choices=rows,chosen=best['base']['path'],peak=peak_rss())
        savejson(HERE/'bases.json',out)
        print(out[s]['chosen'],peak_rss(),flush=True)
if __name__=='__main__':main()
