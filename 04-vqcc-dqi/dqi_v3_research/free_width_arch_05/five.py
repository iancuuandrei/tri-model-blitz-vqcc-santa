# SPDX-License-Identifier: Apache-2.0
"""Shared readers for the eight joins. No computation outside the local workspace."""
from pathlib import Path
import sys
HERE5=Path(__file__).resolve().parent
OLD4=HERE5.parent/'free_width_arch_04'
for sub in (OLD4,OLD4/'chair'):sys.path.insert(0,str(sub))
from four import *
from live import live
CUTS=(22,23,24,25,27,29,31,33)
ENDS=(23,24,25,27,29,31,33,35)
WIDTH={m:2*(b-m) for m,b in zip(CUTS,ENDS)}
def bank():
    x=np.load(HERE5/'tmp'/'route.npy',mmap_mode='r',allow_pickle=False)
    assert x.shape==(103078,61) and x.dtype==np.uint16
    return x
def batches5(cohort='all',size=4096):
    # For 18<=k<=35, if level>=k, all unit advances up to k are defined.
    # level=0 denotes a different cut or an inapplicable first three-step path.
    sl=COHORTS[cohort]
    for pos,z in pieces(live(18)[sl],size):
        w=bank()[sl][pos:pos+z.shape[1]].T.astype(np.int32)
        d,q,e=ag.decode(z,18)
        # f[t-1] is the two-coefficient multiplier producing d_(18+t).
        yield pos,dict(d=d,q=q,e=e,level=w[0],f=w[1:35].reshape(17,2,-1),Y=w[35:61])
def subset(v,sel):
    return {k:x[...,sel] for k,x in v.items()}
def site(v,k):
    t=k-18; n=WIDTH[k];a=v['d'];b=v['q']
    for f in v['f'][:t]:
        a,b=prod(f,a)^sh(b,2),a
    return a,b,v['e'][2*t:2*t+n],v['Y'][2*t-8:2*t-8+n]
def rec5(k):return read(HERE5/'receipts'/(k+'.json'))
def done5(k,v,p):
    assert p['net_saving'] is None and p['build'] is False
    if '--fast' in sys.argv:return
    assert psutil.Process().memory_info().peak_wset<400000000
    dest=HERE5/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=v,PROJECTED=p),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,digest(dest),flush=True)
def score5(cost):return whole3(67512+cost)
def room5(goal=290):return budget3(889,goal)-67512
