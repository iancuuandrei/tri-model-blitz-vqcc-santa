# SPDX-License-Identifier: Apache-2.0
"""Pareto controls on a fixed grid. Keep the SOS gap floor as an inequality."""
from finish import *
from dual import pack
from topology import decode_on
from hashlib import sha256
from scipy.linalg import solve_triangular
def align(W,O,rounds=85):
    # Right orthogonal transformations preserve both the two-body matrix
    # and absorbed one-body shift. Descend the exact normalization.
    X=np.concatenate([W,(O+W.sum(1))[:,None,:]],1)
    Q=np.broadcast_to(np.eye(W.shape[2]),(len(W),W.shape[2],W.shape[2])).copy()
    def val(Z):return np.sum(np.sum(np.abs(Z),axis=1)**2)
    v=val(X);step=.008
    for _ in range(rounds):
        Z=X@Q
        grad=X.transpose(0,2,1)@(np.sign(Z)*np.sum(abs(Z),axis=1,keepdims=True))
        B=Q.transpose(0,2,1)@grad
        grad=Q@(B-B.transpose(0,2,1))
        p,_,a=np.linalg.svd(Q-step*grad)
        candidate=p@a
        e=val(X@candidate)
        if e<v:Q=candidate;step*=1.17;v=e
        else:step*=.42
    return W@Q,(O[:,None,:]@Q)[:,0]
def attempt(src,dst,A,G,M,D,U,E,q,W,price,rounds):
    Y=makeY(U,W)
    o0=signed_offsets(A,Y,D,W,price)
    o,oq,rec=one(A,Y,o0,7,np.ones(75,np.int64),None,rounds,[])
    alt=correct(W,o,A,Y,G)[:2]
    h=A-unpack(o@Y)
    H=from_words(oq,7)
    candidates=[]
    for mode,(R,O) in enumerate([(W,o.reshape(W.shape[0],W.shape[-1])),alt]):
        y=makeY(U,R)
        row=metrics(A-unpack(O.ravel()@y),G,R,O,H,np.linalg.norm(y.T@y-M))
        row['mode']=mode
        if row['E_gap']<=3.914898:continue
        print(src,price,mode,'pre-alignment',row,flush=True)
        a,b=align(R,O)
        y=makeY(U,a)
        post=metrics(A-unpack(b.ravel()@y),G,a,b,H,np.linalg.norm(y.T@y-M))
        assert abs(row['error_2']-post['error_2'])<1e-10
        assert abs(row['E_gap']-post['E_gap'])<1e-9
        if post['Lambda']<=row['Lambda']:row=post;R=a;O=b
        row.update(tilt=price,shape=R.shape,mode=mode)
        candidates.append((row,R,O))
    allq=np.concatenate([oq,q.reshape(-1,n-1)])
    return candidates,allq
def frontier(src,tag):
    f=np.load('reference.npz')
    M,A,G,D=f['v'],f['a'],float(f['g0']),pack(np.load('density.npy'))
    z=np.load(src+'.npz')
    E=z['tree_edges'];q=z['angle_words'];W=z['w'];edges[:]=E
    U=decode_on(q,E)
    best=None;recs=[]
    for price in (.08,.03,.15,.22,.0):
        trial,allq=attempt(src,tag,A,G,M,D,U,E,q,W,price,42)
        for row,R,O in trial:
            recs.append(row)
            merit=(max(0.,row['error_1']-.01997),row['error_2'],row['lambda_eff'])
            if best is None or merit<best[0]:best=merit,row,R,O,allq
        if best[1]['error_1']<.01997:break
    _,row,R,O,allq=best
    print(tag,row,flush=True)
    path=Path(tag+'.npz')
    np.savez(path,U=U,W=R,H2_I=O+R.sum(1),tree_edges=E,angle_words=allq,brot=7,**ref.load_fixed_shifts())
    Path(tag+'.json').write_text(json.dumps(dict(**row,sha256=sha256(path.read_bytes()).hexdigest(),trials=recs),indent=2))
if __name__=='__main__':
    for job in sys.argv[1:]:frontier(job,job+'-best')
