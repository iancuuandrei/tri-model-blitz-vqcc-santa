# SPDX-License-Identifier: Apache-2.0
"""Per-row parity code with minimum angular loss at each branch."""
from evaluate import *
from topology import decode_on
from dual import pack
from refine import correct,offsets
from offset import signed_offsets
from itertools import product

def incoming(q,E):
    m=np.ones((len(q),76))
    amp=np.empty_like(q,dtype=np.float64)
    for k,(a,b) in enumerate(E):
        v=q[:,k]*np.pi/64
        amp[:,k]=m[:,a]
        m[:,b]=m[:,a]*np.sin(v);m[:,a]*=np.cos(v)
    return abs(amp)
def combos(J,ck):
    if ck==0:return []
    if J==6:return {1:[63],2:[27,54],3:[42,51,60],4:[42,51,60,19]}[ck]
    return {1:[31],2:[15,22],3:[7,25,21]}[ck]
def project(q,E,J,ck,phase=0):
    a=incoming(q,E);cost=a**2
    z=q.copy()
    rng=np.random.default_rng(59+phase)
    for k in range(0,75,J):
        w=z[:,k:k+J];d=w.shape[1]
        m=combos(J,ck)
        words=np.arange(1<<d)
        for mask in m:words=words[np.array([(int(i)&mask).bit_count()%2==0 for i in words])]
        C=(words[:,None]>>np.arange(d))&1
        code=w&1
        loss=cost[:,k:k+J]*(1.-2.*code)
        target=C[np.argmin(loss@C.T,axis=1)]
        sign=rng.choice([-1,1],w.shape)
        w[:]=(w+sign*(target^code))%128
    return z
def diagnostic(src,J):
    Z=np.load(src+'.npz');q=Z['angle_words'];E=Z['tree_edges'];W=Z['W']
    ref0=np.load('reference.npz')
    M=ref0['v'];A=ref0['a'];G=float(ref0['g0'])
    O=Z['H2_I']-W.sum(1)
    Y=makeY(Z['U'],W)
    rec=[]
    a=incoming(q,E)
    for ck in [1,2,3]:
        w=project(q,E,J,ck)
        V=decode_on(w,E)
        y=makeY(V[76:].reshape(Z['U'].shape),W)
        H=A-unpack(O.ravel()@y)
        r=metrics(H,G,W,O,V[:76],np.linalg.norm(y.T@y-M))
        r.update(checks=ck,changes=int((w!=q).sum()),live=int(((w!=q)&(a>1.e-10)).sum()))
        print(src,J,r,flush=True)
        rec.append(r)
    Path(src+'-parity'+str(J)+'.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
    for name in sys.argv[1:]:
        for J in [5,6]:diagnostic(name,J)
