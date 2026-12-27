# SPDX-License-Identifier: Apache-2.0
"""Search for positive diagonal rank witnesses. Re-evaluate the exact witness inequality."""
from raw import *
import json
def compute():
    G=np.load('reference.npz')['v']
    D=G[i==j,:][:,i==j];P=unpack(G.diagonal()/fac)
    assert np.allclose(P,P.T)
    rng=np.random.default_rng(501)
    rows=[]
    for b in range(1,77):
        A=D-b*P
        x=np.column_stack([np.ones(n),rng.uniform(size=(n,9))])
        x/=np.linalg.norm(x,axis=0)
        step=np.linalg.norm(A,ord=2)
        for _ in range(110):
            x=np.maximum(0,x+A@x/step)
            x/=np.maximum(np.linalg.norm(x,axis=0),1e-14)
        vals=np.sum(x*(A@x),axis=0)
        w=x[:,np.argmax(vals)]
        if np.linalg.norm(w)<.99 or vals.max()<=0:break
        assert np.min(w)>=0
        coef_norm=np.sqrt((1+b*b/2)*np.sum(w*w)**2+(b*b/2-2*b)*np.sum(w**4))
        coeff=w@A@w
        err=coeff/coef_norm
        # Direct inner product and packed norm cross-check.
        if b in (1,7,10,15) or err<.04:
            p=pack(np.diag(w))
            witness=np.outer(p,p)
            witness.flat[::len(i)+1]-=b*w[i]*w[j]
            assert abs((G*witness).sum()-coeff)<1.e-10
            assert abs(np.linalg.norm(witness)-coef_norm)<1.e-10
        print(b,round(1000*err,6),w@D@w,w@P@w,flush=True)
        rows.append(dict(B=b,lower_mHa=1000*err,weights=w.tolist(),norm=coef_norm,profit=coeff))
        if err<.02:break
    bmin=max([a['B'] for a in rows if a['lower_mHa']>20]+[0])+1
    Path('witness.json').write_text(json.dumps(dict(Bmin=bmin,witnesses=rows,plain_trace=float(np.trace(D*0)+D.sum()),plain_gram_trace=float(P.sum())),indent=2)+'\n')
if __name__=='__main__':compute()

