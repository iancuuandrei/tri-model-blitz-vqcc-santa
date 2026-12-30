"""Verify a bound for all angles, arbitrary wraps, global offsets and bit orientations.
Run with: python -B dual.py [joint36|offset36|joint_replay]
"""
from pathlib import Path
import math, json, sys, hashlib
from fractions import Fraction
import numpy as np
here=Path(__file__).resolve().parent
folder=sys.argv[1] if len(sys.argv)>1 else 'joint36'
assert folder in ('joint36','offset36','joint_replay','replay36','fusion_replay','fusion36')
gen=here/folder
sys.path.insert(0,str(gen))
from angles import features,fit,WITNESS
# Short certificate. It can be checked without solving the LP.
z=[0,0,-142464,-120375,-98120,-148739,-41928,-184990,-105326,-264230,-452070,-2763,-18731,-300684,-401331,0,0,0,209925,7995,44919,0,7255,3995,46927,343386,235802,15368,354815,534577,192252,161784,64489,58262]
M=1<<64
A,err,tol=features(np.array(WITNESS,np.int64))
assert len(WITNESS)==len(z) and min(WITNESS)>3 and sum(z)==0
assert all(sum(int(a)*v for a,v in zip(row,z))==0 for row in A.T)
def target(x):
    # nearest tick and truncated tolerance via integer inequalities
    h=math.isqrt(M*M//x)
    r=h+int((2*h+1)**2*x<4*M*M)
    assert (2*r-1)**2*x<=4*M*M<=(2*r+1)**2*x
    return r,h>>24
for x,b,e,t in zip(WITNESS,A,err,tol):
    r,s=target(x)
    assert s==int(t) and (sum(int(q)<<(28+j)for j,q in enumerate(b))-r-int(e))%M==0
D=sum(int(t)*abs(v)for t,v in zip(tol,z))
C=sum(int(e)*v for e,v in zip(err,z))%M
H=min(C,M-C)
N=sum(map(abs,z))
# For any admissible set of signed errors E_i, sum z_i E_i is fixed
# modulo a full turn. Its magnitude is at least H and at most D - N*margin.
bound=Fraction(D-H,N)
cfg=fit()
assert str(bound)==cfg['bound']
receipt=gen/'output/domain.json'
matched=receipt.is_file()
if matched:
    log=json.loads(receipt.read_bytes())
    assert log['kmx_sha256']==hashlib.sha256((gen/'output/invsqrt.kmx').read_bytes()).hexdigest()
    assert log['margin']==cfg['margin'] and not log['phase_mismatches'] and not log['mask_mismatches']
m=cfg['margin']
out=dict(generator=folder,domain_receipt_matched=matched,scope='33 fixed logical selectors with any angles, any constant, complements and arbitrary whole-turn shifts. Direct eighth-turn features held fixed.',
         weighted_rows=[(x,w)for x,w in zip(WITNESS,z)if w],l1=N,weighted_tolerance=D,
         circular_distance=H,bound=str(bound),floor_ticks=int(bound),achieved_ticks=m,
         possible_extra_ticks=int(bound)-m,possible_extra_points=36*33*.56/4*math.log2(int(bound)/m))
(here/(folder+'_dual.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k!='weighted_rows'}))

