# SPDX-License-Identifier: Apache-2.0
"""Emit full fixed-policy passes for scaling, plus structured ablations."""
from static82 import *
def fast(name):
    p='tables/'+name+'.npz'
    q=np.load(p)['angle_words'];rr=[]
    for k in range(15):
        prev=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
        post=q[:,5*k:5*k+5]
        if modes(prev,post)[1] in (6,8):r=emit_static(q,k)
        else:r=emit(q,k,beam=0,fast=True)
        rr.append(r)
    rec=dict(name=name,archive_sha256=sha(p),rows=rr,ccx=sum(v['ccx'] for v in rr),
             max_q=max(v['nq'] for v in rr),mutations=sum(v['killed'] for v in rr),peak=check())
    print(name,rec['ccx'],flush=True)
    save('results/'+name+'_fast.json',rec)
if __name__=='__main__':
    stages=[1,2,4,6,8,10,11]
    for family in sys.argv[1:]:
        if family in ('wide','tail'):
            for n in stages:fast(f'{family}{n:02d}')
        elif family=='stress':
            for m,L in [(24,15),(24,12),(24,10),(24,8),(22,6)]:fast(f'f2_{m}_{L}')
        else:fast(family)
