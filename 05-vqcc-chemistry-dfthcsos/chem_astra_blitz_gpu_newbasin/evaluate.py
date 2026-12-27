# SPDX-License-Identifier: Apache-2.0
"""High-precision paired measurement and fixed-spectrum gap adjustment."""
from angles import *
from dual import makeY
from scipy.optimize import linear_sum_assignment
import json,time
def assignment(h,rows):
    ev,vec=np.linalg.eigh(h)
    rows=rows/np.linalg.norm(rows,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-np.abs(rows@vec))
    vals=np.empty_like(ev)
    vals[rr]=ev[cc]
    return np.linalg.norm(rows.T@(rows*vals[:,None])-h)
def metrics(h,g0,w,off,rows,err):
    ev=np.linalg.eigvalsh(h)
    gap=g0+abs(ev).sum()-ev.sum()+.5*np.sum(off**2)
    lam=abs(ev).sum()+math.lambda_h2(w,off)
    e1=assignment(h,rows)
    return dict(error_1=float(e1),error_2=float(err),Lambda=float(lam),Lambda1=float(abs(ev).sum()),
            E_gap=float(gap),lambda_eff=float(np.sqrt(gap*(2*lam-gap))),E_SOS=float(ref.UPPER_ENERGY-gap),
            pass_metrics=bool(max(e1,err)<=.02 and lam>49 and 3.914898<gap<2*lam))
class Evaluator:
    def __init__(self):
        f=np.load('reference.npz')
        self.a=f['a']
        self.g0=float(f['g0'])
        self.v=f['v']
        self.d=pack(np.load('density.npy'))
    def eval(self,u,w,b=0,ow=None,off=None,target=None):
        w=w.astype(float)
        y=makeY(u,w)
        if off is None:off=-(y@self.d).reshape(w.shape[0],w.shape[2])
        h=self.a-unpack(off.ravel()@y)
        ev,v=np.linalg.eigh(h)
        if target is not None:
            # W X is invariant, while the SOS quadratic penalty is rescaled exactly.
            c=self.g0+abs(ev).sum()-ev.sum()
            ratio=np.sqrt(.5*np.sum(off**2)/(target-c))
            w=w*ratio
            y=y*ratio
            off=off/ratio
        err=np.linalg.norm(y.T@y-self.v)
        if b:
            if ow is None:ow=words(encode(v.T),b)
            rows=from_words(ow,b)
        else:rows=v.T
        return metrics(h,self.g0,w,off,rows,err),w,off,h,ow
    def read(self,name,target=3.9151):
        f=np.load(name+'.npz')
        b=int(f['bits']) if 'bits' in f else 0
        if b:assert float(f['progress'])==1.
        u=f['u'] if not b else from_words(f['angle_words'],b)
        row,w,off,h,ow=self.eval(u,f['w'],b,target=target)
        row.update(name=name,brot=b,shape=list(w.shape))
        return row
if __name__=='__main__':
    ev=Evaluator()
    out=[]
    for name in sys.argv[1:]:
        row=ev.read(name)
        print(row,flush=True)
        out.append(row)
        Path('metrics-'+name+'.json').write_text(json.dumps(row,indent=2)+'\n')
