"""Local numerical and affine-cut screens. Run python -B experiment.py."""
import os
for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[v] = '1'
import hashlib, json, math, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CONTROL=HERE.parent/'chair'/'fusion36'
sys.path.insert(0,str(CONTROL))
from core import norm_root
from vendor import imodel as M
from numeric import main, reference
from exception import offset
from router import observable
from angles import fit

N=3133452
STAGES=json.loads((CONTROL/'output/stages.json').read_text())
DIGEST=hashlib.sha256((CONTROL/'output/invsqrt.kmb').read_bytes()).hexdigest()
assert DIGEST==STAGES['kmb_sha256']=='117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2'
ENC=fit()
BASE=STAGES['expected_toffolis']
FEE=STAGES['rotation_equivalents']+STAGES['direct_t']/4
def fixed(*stages):
    return BASE-sum(t['expected'] for t in STAGES['stages'] if t['stage'] in stages)
REST=fixed('DIV2','FIVE','LIFT','RECOVER')
REST1=fixed('DIV2','FIVE','LIFT','RECOVER','BM','BM_HEAD','BM_TAIL')
assert REST==1060 and REST1==644.75
def front(x):
    k,_,q,dr=M.norm_root(x)
    m=x<=3
    if m.any():
        k[m]=8
        _,_,q[m],dr[m]=M.norm_root(np.asarray(norm_root.SMALL_N,dtype=np.int64)[x[m]-1])
    s,_=M.div1(q,dr)
    D=M.div2_dividend(s,k*0)^np.maximum(0,k-7)
    return k,q,D

def fullphase(y,k,x):
    w=observable(y,k)
    phase=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    phase+=np.uint64(ENC['bias']%(1<<64))
    for j,d in enumerate(ENC['delta']):
        phase+=(((w>>j)&1)*d).astype(np.uint64)
    return phase

class Basis:
    def __init__(self,n):
        self.b={};self.add((1<<n)-1)
    def add(self,b):
        while b:
            p=b.bit_length()-1
            if p not in self.b:
                self.b[p]=b
                return
            b^=self.b[p]
    def update(self,vec):
        for z,n in vec:
            for j in range(n):
                self.add(int.from_bytes(np.packbits((z>>j)&1,bitorder='little'),'little'))
        return len(self.b)-1

def trace_rank(x,words,nominal=36,rest=REST):
    # Each tuple lists (integer-column, little-endian bit count) at one live cut.
    b=Basis(len(x));rows=[];live=[]
    for cut in words:
        rows.append(b.update(cut))
        live.append(Basis(len(x)).update(cut))
    peak=max(live)
    # Forward starts with exactly the specified cut. Reverse has at most Q
    # independent coordinates and must expose these same windows somewhere.
    def floor(q,fee):
        return q*(rest+rows[-1]-rows[0]+max(0,rows[-1]-q)+fee)
    return dict(entry=rows[0],trace=rows[-1],live=live,peak=peak,
                forward_min=rows[-1]-rows[0],reverse_min_at_nominal=max(0,rows[-1]-nominal),
                min_score_control_fee=floor(max(nominal,peak),FEE),
                min_score_free_phase=floor(max(nominal,peak),0),
                score_free_width_control_fee=floor(nominal,FEE))

def split(q,D,t,mode='nearest',record=None,k=None):
    # Signed high t+1 bits retained only while their weight can matter.
    # The retained bin uses its exact midpoint, including negative D.
    T=2*D+1
    d=2*q+1
    h=(d<<18)-(((T>>(18-t))<<(18-t))+(1<<(17-t)))
    v=T.copy()
    u=-(v<0).astype(np.int64)
    bad=np.zeros_like(v,dtype=bool)
    if record is not None:
        fixed=[(q,7),(np.minimum(k,7),3)]
        record.append(fixed+[(D,18)])
    for j in range(1,20):
        r=j+8
        s=(v<0).astype(np.int64)
        p=r-1 if mode=='nearest' else r-1-s
        a=(h>>r)+((h>>p)&1)
        v=v+(2*s-1)*a
        b=20-j
        bad|=(v<-(1<<(b-1)))|(v>=(1<<(b-1)))
        v=((v+(1<<(b-1)))&((1<<b)-1))-(1<<(b-1))
        u=2*u+1-(v<0)
        if record is not None:
            # At the next update the *remaining* tail is a prefix of D.
            # H bits >=18 contain q and the original sign of D.
            stop=j+9-(1 if mode=='nearest' else 2)
            held=min(t+1,max(0,19-stop)) if j<19 else 0
            record.append(fixed+[(v,b),(u>>1,j),(D>>(18-held),held)])
    return u,bad

def evidence(n=8192):
    x=np.unique(np.r_[np.arange(1,133),np.random.default_rng(103).integers(1,N+1,n)])
    k,q,D=front(x)
    out={}
    for t in (2,4,5,6,7,8,9,10,11,12,16):
        for mode in ('nearest','dual'):
            cuts=[]
            u,bad=split(q,D,t,mode,cuts,k)
            y,_=main(q,u)
            target,tol=reference(x)
            slack=tol-np.abs((fullphase(y,k,x)-target).view(np.int64))
            r=trace_rank(x,cuts)
            r.update(sample_fail=int((slack<0).sum()),min_slack=int(slack.min()),
                     overflow=int(bad.sum()),worst_x=int(x[slack.argmin()]))
            out[f'{t}_{mode}']=r
    return dict(hash=DIGEST,fee=FEE,rest=REST,rest_online=REST1,
                budget=58000/36-REST-FEE,budget_online=58000/36-REST1-FEE,
                count=len(x),profiles=out)

if __name__=='__main__':
    result=evidence()
    for tag,a in result['profiles'].items():
        print(tag, a['peak'],a['forward_min'],round(a['min_score_control_fee']),a['sample_fail'],a['overflow'])
    (HERE/'screen.json').write_text(json.dumps(result,indent=2)+'\n')
