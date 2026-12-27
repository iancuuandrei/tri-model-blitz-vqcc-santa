# SPDX-License-Identifier: Apache-2.0
"""Generic fixed-table entry. Fall back to the exact hierarchical construction
when a six-output factorization cannot interpolate the partial bank."""
from pathlib import Path
import numpy as np,sys
from discover import Dataset,Random,check,generic
from material import encode
from ablation import construct
def run(path,folder):
    w=np.load(path,allow_pickle=False)['angle_words'].astype(np.int64)
    folder=Path(folder);folder.mkdir(parents=True)
    for k in range(15):
        t=Dataset(w,k);check(t)
        rng=Random(1777*k+1971);t.parity(rng)
        plan=folder/f'angle_k_{k}.plan'
        try:
            r=generic(t,rng)
            info=encode(w,r,plan,save=False)
            print(k,'paired',info['ccx'],flush=True)
        except (ValueError,AssertionError):
            d=w[:,5*k:5*k+5]^(w[:,5*k-5:5*k] if k else 0)
            meta=construct(d,k,False,folder)
            plan.write_bytes((folder/'masked'/f'{k}.plan').read_bytes())
            print(k,'sliced',meta['ccx'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
