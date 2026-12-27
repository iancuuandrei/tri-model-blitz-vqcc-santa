# SPDX-License-Identifier: Apache-2.0
"""Fit identity offsets and 76 one-body angle rows against a cold integer grid."""
from finish import *
from dual import pack
from topology import decode_on,encode_on
from hashlib import sha256
def evaluate(tag,dst,prices=(.21,.08,.32),rounds=25):
    z=np.load(tag+'.npz',allow_pickle=False)
    E=z['tree_edges'];edges[:]=E
    q,W=z['angle_words'],z['w']
    U=decode_on(q,E)
    f=np.load('reference.npz')
    M,A,G,D=f['v'],f['a'],float(f['g0']),pack(np.load('density.npy'))
    Y=makeY(U,W)
    e0=float(np.linalg.norm(Y.T@Y-M))
    best=None;records=[]
    for price in prices:
        o0=signed_offsets(A,Y,D,W,price)
        o,oq,rec=one(A,Y,o0,7,np.ones(75,np.int64),None,rounds,[])
        x=from_words(oq,7)
        R,O,H=correct(W,o,A,Y,G)
        y=makeY(U,R)
        row=metrics(A-unpack(O.ravel()@y),G,R,O,x,np.linalg.norm(y.T@y-M))
        row.update(tilt=price,raw_error_2=e0,one_mha=(np.array(rec)*1000).tolist(),shape=W.shape)
        records.append(row)
        print(tag,price,{k:row[k] for k in ('error_1','error_2','E_gap','Lambda','lambda_eff','pass_metrics')},flush=True)
        key=(max(0.,row['error_1']-.01993),max(0.,row['error_2']-.01995),row['lambda_eff'])
        if best is None or key<best[0]:best=key,row,R,O,oq
        if row['error_1']<.01993:break
    _,row,R,O,oq=best
    allq=np.concatenate([oq,q.reshape(-1,n-1)])
    assert np.array_equal(allq[n:],q.reshape(-1,n-1))
    path=Path(dst+'.npz')
    np.savez(path,U=U,W=R,H2_I=O+R.sum(1),tree_edges=E,angle_words=allq,brot=7,**ref.load_fixed_shifts())
    Path(dst+'.json').write_text(json.dumps(dict(**row,sha256=sha256(path.read_bytes()).hexdigest(),trials=records),indent=2))
if __name__=='__main__':
    for job in sys.argv[1:]:evaluate(job,job+'-joint')
