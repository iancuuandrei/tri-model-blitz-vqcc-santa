# SPDX-License-Identifier: Apache-2.0
"""Keep each group's one-body absorption exactly fixed when varying C."""
from raw import *
from dual import makeY
from evaluate import metrics
from rank import ranks
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import json,time
def polar(a):
    p,_,q=np.linalg.svd(a,full_matrices=False)
    return p@q
def spin(V,O,W,iters=100):
    # Start near the old coefficient gauge by dropping a column with a
    # large component in the space orthogonal to the new span.
    C=V.shape[-1]
    sel=[]
    for u,w in zip(V,W):
        from scipy.linalg import qr
        order=qr(u.T@w,pivoting=True,mode='economic')[2][:C]
        sel.append(w[:,order])
    R=polar(V.transpose(0,2,1)@np.array(sel))
    norm=np.linalg.eigvalsh(V.transpose(0,2,1)@V)[:,-1,None,None]
    for k in range(iters):
        z=V@R
        R=polar(R-(V.transpose(0,2,1)@np.minimum(0,z))/norm)
    return V@R,(O[:,None,:]@R).squeeze(1)
def run(src):
    z=dict(np.load(src+'-measured.npz',allow_pickle=False))
    U=z['U'];W=z['W'];O=z['H2_I']-W.sum(1)
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    nr,B,c0=W.shape
    P=U[:,:,i]*U[:,:,j]*fac
    Q,R=np.linalg.qr(P.transpose(0,2,1),mode='reduced')
    OO=np.linalg.norm(O,axis=1,keepdims=True)
    p=O/OO
    H=(W@p[...,None])
    Y=R@H
    Z=R@(W-H*p[:,None,:])
    S=Z@Z.transpose(0,2,1)
    target=M-(Q@Y).squeeze(-1).T@(Q@Y).squeeze(-1)
    At=Q.transpose(0,2,1)@target@Q
    cross=Q.transpose(0,2,1)[:,None]@Q[None]
    ev0,A0=np.linalg.eigh(S)
    records=[]
    for c in [47,46,45,44,43]:
        d=c-1
        e=ev0[:,-d:];V=A0[:,:,-d:]*np.sqrt(e[:,None,:])
        S=V@V.transpose(0,2,1)
        for iter in range(20):
            for r in range(nr):
                T=cross[r]@S@cross[r].transpose(0,2,1)
                G0=At[r]-(T.sum(0)-T[r])
                lam,E=np.linalg.eigh(G0)
                V[r]=E[:,-d:]*np.sqrt(np.maximum(lam[-d:],0.))
                S[r]=V[r]@V[r].T
            if iter not in (0,4,19):continue
            val=(Q@V).transpose(0,2,1).reshape(nr*d,-1)
            err=np.linalg.norm(val.T@val-target)
            print('fixed',c,iter,err*1e3,flush=True)
            records.append(dict(c=c,it=iter,fixed=err))
        F=np.concatenate([H,np.linalg.solve(R,V)],axis=2)
        D=np.zeros((nr,c));D[:,0]=OO[:,0]
        if err<.0203:
            nrw,no=spin(F,D,W,80)
            actual=makeY(U,nrw)
            rows=math.reconstruct_u_vectors(z['angle_words'][:76]/128,z['tree_edges'])
            report=metrics(A-unpack(no.ravel()@actual),G,nrw,no,rows,np.linalg.norm(actual.T@actual-M))
            print(c,'polar',report,flush=True)
            records[-1]['polar']=report
            np.savez(src+'-c'+str(c)+'.npz',W=nrw,O=no)
        Path(src+'-deflate.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':run(sys.argv[1])
