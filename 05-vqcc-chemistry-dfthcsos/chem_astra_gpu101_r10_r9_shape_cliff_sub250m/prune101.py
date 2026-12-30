# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Private-block rank truncation adapted from #90 shrink90.py."""
from evaluate95 import *
from physics import D,proj
from scipy.linalg import solve_triangular, orthogonal_procrustes, qr
def reduce_vectors(raw,u,w,c,tie,sweeps=12):
    r,b,_=w.shape
    p=proj(u).reshape(r,b,D)
    L=np.linalg.cholesky(p@p.transpose(0,2,1))
    q=np.concatenate([solve_triangular(l,v,lower=True,check_finite=False) for l,v in zip(L,p)])
    cross=(q@q.T).reshape(r,b,r,b).transpose(0,2,1,3)
    target=np.array([(z@raw.M)@z.T for z in q.reshape(r,b,D)])
    def psd(h):
        d,v=np.linalg.eigh(h)
        return v[:,-c:]*np.sqrt(d[-c:].clip(0))
    z=L.transpose(0,2,1)@w
    t=np.array([psd(f@f.T) for f in z])
    keep=[qr(f,mode='economic',pivoting=True,check_finite=False)[2][:c] for f in z]
    projected=np.empty((r,r,b,c))
    for j in range(r): projected[:,j]=cross[:,j]@t[j]
    history=[]
    for k in range(sweeps+1):
        if k in (0,1,4,sweeps):
            out=[]
            for l,x,old,ids in zip(L,t,z,keep):
                rot,_=orthogonal_procrustes(x,old[:,ids])
                out.append(solve_triangular(l.T,x@rot,lower=False))
            wj=np.stack(out)
            y=tensor(u,wj,tie)
            history.append(dict(sweep=k,raw_mHa=1000*np.linalg.norm(y.T@y-raw.M)))
        if k<sweeps:
            for i in range(r):
                y=projected[i].transpose(1,0,2).reshape(b,r*c)
                t[i]=psd(target[i]+t[i]@t[i].T-y@y.T)
                projected[:,i]=cross[:,i]@t[i]
    return wj,history
def run(parent,c):
    checkenv()
    p=HERE/'runs'/parent
    r=json.loads((p/'cpu.json').read_text())
    assert r['state_sha256']==digest(p/'state.json')
    z=states.read(p)
    if c==41:assert r['e_c_mHa']<=11.45 and z['w'].shape==(10,127,43)
    else:
        assert c==45 and z['w'].shape==(9,127,48)
        assert json.loads((HERE/'runs/end9/base.cpu.json').read_text())['official']['error_2']<=.0188
    raw=Raw();raw.dual()
    z['w'],history=reduce_vectors(raw,z['u'],z['w'],c,z['tie'])
    dest=HERE/'runs'/('cut'+str(c))
    h=states.save(dest,**z)
    savejson(dest/'run.json',dict(folder=dest.name,source=r['state_sha256'],steps=0,state_sha256=h,shape=list(z['w'].shape),seed=42,beta='rank-reduced',truncation=history))
    evaluate(dest,raw,load()[0])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
