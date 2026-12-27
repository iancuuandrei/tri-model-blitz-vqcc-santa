# SPDX-License-Identifier: Apache-2.0
"""Numerical dual bound with arbitrary signed (even indefinite) block coefficients.

For V = [V_1,...,V_R], V_i with orthonormal columns, define
A(X)=sum_i V_i X_i V_i^T and delta=sigma_min(V)^2.
For block-diagonal X, ||V X V^T||^2 >= delta ||X V^T||^2 = delta ||X||^2.
Thus any residual E=A(X)-M bounds the optimum from below by
||E||^2 - ||A*(E)||^2/delta. No CG convergence assumption is needed.
"""
from raw import *
from dual import makeY
from scipy.linalg import eigvalsh
from time import monotonic
import json
def compute(name,steps=1300):
    z=np.load(name+'.npz',allow_pickle=False)
    U=z['U'];W=z['W']
    U=U/np.linalg.norm(U,axis=2,keepdims=True)
    M=np.load('reference.npz')['v']
    r,b,c=W.shape
    Z=U[...,i]*U[...,j]*fac
    start=monotonic()
    V,R=np.linalg.qr(Z.transpose(0,2,1),mode='reduced')
    V=np.ascontiguousarray(V.transpose(0,2,1))
    C=V.reshape(r*b,-1)@V.reshape(r*b,-1).T
    lam=float(eigvalsh(C,subset_by_index=[0,0],driver='evr')[0])
    assert lam>1.e-10
    gram=np.ascontiguousarray(C.reshape(r,b,r,b).transpose(0,2,1,3))
    orth=max(np.linalg.norm(gram[k,k]-np.eye(b))for k in range(r))
    assert orth<1e-10
    # Conservatively halve the computed minimum eigenvalue for the defect term.
    bound=.5*lam
    print(name,'min gram',lam,'orthogonal',orth,flush=True)
    def forward(x):
        return (V.transpose(0,2,1)@x).transpose(1,0,2).reshape(len(fac),r*b)@V.reshape(r*b,-1)
    def pull(E):
        return (V@E)@V.transpose(0,2,1)
    def gram_mv(x):
        ans=((gram@x[None])@gram.transpose(0,1,3,2)).sum(1)
        return .5*(ans+ans.transpose(0,2,1))
    P=R@W
    x=P@P.transpose(0,2,1)
    E=M-forward(x)
    y=makeY(U,W)
    misfit=np.linalg.norm(E-(M-y.T@y))
    assert misfit<1e-10
    start_err=float(np.linalg.norm(E))
    rhs=pull(E)
    residual=rhs.copy()
    d=residual.copy();rs=float(np.vdot(residual,residual))
    records=[]
    for step in range(1,steps+1):
        v=gram_mv(d)
        alpha=rs/np.vdot(d,v)
        x+=alpha*d
        residual-=alpha*v
        ns=float(np.vdot(residual,residual))
        if step==1 or step%100==0 or step==steps or ns<bound*1e-12:
            E=M-forward(x)
            err2=float(np.vdot(E,E))
            g=pull(E)
            defect=float(np.vdot(g,g))
            row=dict(step=step,lower_mHa=1000*np.sqrt(max(0,err2-defect/bound)),upper_mHa=1000*np.sqrt(err2),
                stationary_norm=np.sqrt(defect),elapsed=monotonic()-start)
            print(row,flush=True)
            records.append(row)
            result=dict(table=name,shape=W.shape,computed_gram_min=lam,defect_denominator=bound,
                orthogonality_F=orth,initial_mHa=start_err*1000,initial_reconstruction=misfit,
                lower_mHa=max(a['lower_mHa'] for a in records),upper_mHa=min(a['upper_mHa'] for a in records),path=records)
            Path(name+'-block.json').write_text(json.dumps(result,indent=2))
            if defect<bound*1e-12:break
        d=residual+(ns/rs)*d
        rs=ns
    return result
if __name__=='__main__':
    for filename in sys.argv[1:]:compute(filename,steps=580)

