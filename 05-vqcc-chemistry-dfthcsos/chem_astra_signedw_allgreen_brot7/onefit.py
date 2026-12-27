# SPDX-License-Identifier: Apache-2.0
"""Exact offset prox in the dual, followed by assigned-spectrum word descent."""
from refine import *
from metrics import weight_diagnostics
def signed_offsets(A,Y,den,W,price,steps=130):
    # Minimize gap + price * (Lambda - gap/2) for *fixed* Y,W.
    # The excess for a column is .25*((a+abs(s+o))^2-o^2).
    # Its o-dependent part is only .5*(s*o+a*abs(s+o)).
    s=W.sum(1).ravel()
    a=abs(W).sum(1).ravel()
    def off(d):
        h=(1.-.5*price)*s-Y@d
        return np.sign(h)*np.maximum(0.,abs(h)-price*.5*a)-s
    x=den.copy();prev=x.copy()
    for k in range(steps):
        H=A-unpack(off(x)@Y)
        d,Q=np.linalg.eigh(unpack(x)-H/7.5)
        nx=pack((Q*np.clip(d,-price,2.))@Q.T)
        x=nx+k/(k+3)*(nx-prev)
        prev=nx
    return off(prev)
def finish(tag,name,tilts,rounds=22,seed=192):
    data=np.load(tag+'.npz',allow_pickle=False)
    W=data['w'];z=data['angle_words'].astype(np.int64)
    assert data['progress']==1 and data['bits']==7
    edges[:]=data['tree_edges']
    U=from_words(z,7)
    f=np.load('reference.npz')
    M=f['v']; A=f['a'];G=float(f['g0']);D=pack(np.load('density.npy'))
    Y=makeY(U,W)
    records=[]
    best=None
    for p0 in tilts:
        o0=signed_offsets(A,Y,D,W,p0)
        R,O,H=correct(W,o0,A,Y,G)
        y=makeY(U,R)
        val=metrics(H,G,R,O,np.linalg.eigh(H)[1].T,np.linalg.norm(y.T@y-M))
        print('base',p0,val,flush=True)
        o,ow,rec=fit_one(A,Y,o0,7,rounds,seed)
        R,O,H=correct(W,o,A,Y,G)
        q=np.concatenate((ow,z.reshape(-1,n-1)))
        gauge=canonical(q,7)
        rows=from_words(gauge,7)
        refrows=from_words(q,7)
        dev=float(np.max(abs(rows-np.sign((refrows*rows).sum(1))[:,None]*refrows)))
        assert dev<1.e-13
        Ur=rows[n:].reshape(U.shape)
        y=makeY(Ur,R)
        H=A-unpack(O.ravel()@y)
        r=metrics(H,G,R,O,rows[:n],np.linalg.norm(y.T@y-M))
        r.update(tilt=p0,seed=seed,pre_fit=val,gauge_error=dev,**weight_diagnostics(Ur,R,O,H,G,r))
        r['ranks']=ranks(gauge,7)
        print('one result',name,r,flush=True)
        key=(max(0.,r['error_1']-.01999)+.05*max(0.,r['lambda_eff']-46.90),r['error_2'],r['lambda_eff'])
        r.update(trace=rec)
        records.append(r)
        if best is None or key<best[0]:
            np.savez(name+'.npz',U=Ur,W=R,H2_I=O+R.sum(1),**ref.load_fixed_shifts(),tree_edges=edges,angle_words=gauge,brot=7)
            r['sha256']=sha256(Path(name+'.npz').read_bytes()).hexdigest()
            best=(key,r)
        Path(name+'.json').write_text(json.dumps(dict(selected=best[1],trials=records),indent=2))
    print('selected',name,best[0],flush=True)
    return best[1]
if __name__=='__main__':finish(sys.argv[1],sys.argv[2],[float(p) for p in sys.argv[3:]])
