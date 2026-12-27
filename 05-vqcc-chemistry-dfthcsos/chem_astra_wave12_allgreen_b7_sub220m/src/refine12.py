# SPDX-License-Identifier: Apache-2.0
"""Reoptimize the 76 one-body rows without losing the paired low syndromes."""
from packing12 import *
from onebody import polish,edges,from_words
def run(src,dst):
    z=dict(np.load(src+'.npz',allow_pickle=False));E=z['tree_edges'];q=z['angle_words'].astype(np.int64)
    W=z['W'];R,B,C=W.shape;ev,U,Y,O,mu1,mu2,amp=prepare(z)
    edges[:]=E
    ow=q[:76].copy()
    o=O.ravel();base=o.copy();best=None;trace=[]
    stride=np.r_[np.ones(5,dtype=np.int64),np.full(70,2,np.int64)]
    for i in range(24):
        H=ev.a-unpack(o@Y)
        ow,e=polish(H,ow,7,steps=25 if i==0 else 10,seed=481+i,stride=stride)
        assert np.all(((q[:76,5:]^ow[:,5:])&1)==0)
        a,b,h=correct(W,o,ev.a,Y,ev.g0)
        y=makeY(z['U'],a)
        res=metrics(h,ev.g0,a,b,from_words(ow,7),np.linalg.norm(y.T@y-ev.v))
        trace.append(res)
        key=(max(0.,res['error_1']-.01988,res['error_2']-.01990),res['error_2'],res['error_1'])
        if best is None or key<best[0]:best=key,a,b,ow.copy(),res
        if key[0]==0 or (i>7 and res['error_1']>.021):break
        _,o=offsets(ev.a,Y,o,from_words(ow,7),base,ridge=.0004 if i<4 else .000075)
    key,a,b,ow,rec=best
    q[:76]=ow
    z.update(W=a,H2_I=a.sum(1)+b,angle_words=q)
    path=Path(dst+'.npz');np.savez(path,**z)
    Path(dst+'.json').write_text(json.dumps(dict(**rec,sha256=sha256(path.read_bytes()).hexdigest(),trace=trace),indent=2))
    print(src,dst,len(trace),rec,flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:run(*job.split(':'))
