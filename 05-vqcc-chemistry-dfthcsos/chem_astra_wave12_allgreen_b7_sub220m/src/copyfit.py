# SPDX-License-Identifier: Apache-2.0
"""Expand or contract rank while preserving the offset direction, based on #37 deflate."""
from frontier import align
from evaluate import *
from scipy.linalg import qr
from hashlib import sha256

def polar(a):
    p,_,q=np.linalg.svd(a,full_matrices=False)
    return p@q
def spin(V,O,W,iters=100):
    c=V.shape[-1]
    sel=[]
    for u,w in zip(V,W):
        order=qr(u.T@w,pivoting=True,mode='economic')[2][:c]
        sel.append(np.pad(w[:,order],((0,0),(0,c-len(order)))))
    R=polar(V.transpose(0,2,1)@np.array(sel))
    norm=np.linalg.eigvalsh(V.transpose(0,2,1)@V)[:,-1,None,None]
    for k in range(iters):
        z=V@R
        R=polar(R-(V.transpose(0,2,1)@np.minimum(0,z))/norm)
    return align(V@R,(O[:,None,:]@R).squeeze(1))

def run(src,cs):
    z=dict(np.load(src+'.npz',allow_pickle=False))
    U=z['U'];W=z['W'];O=z['H2_I']-W.sum(1)
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    nr,B,c0=W.shape
    P=U[:,:,i]*U[:,:,j]*fac
    Q,R=np.linalg.qr(P.transpose(0,2,1),mode='reduced')
    OO=np.linalg.norm(O,axis=1,keepdims=True)
    p=O/OO
    H=W@p[...,None]
    Y=R@H
    Z=R@(W-H*p[:,None,:])
    S=Z@Z.transpose(0,2,1)
    target=M-(Q@Y).squeeze(-1).T@(Q@Y).squeeze(-1)
    At=Q.transpose(0,2,1)@target@Q
    cross=Q.transpose(0,2,1)[:,None]@Q[None]
    ev0,A0=np.linalg.eigh(S)
    records=[]
    rows=math.reconstruct_u_vectors(z['angle_words'][:76]/64,z['tree_edges'])
    for c in cs:
        d=c-1
        e=ev0[:,-d:];V=A0[:,:,-d:]*np.sqrt(e[:,None,:].clip(min=0.))
        S=V@V.transpose(0,2,1)
        for it in range(24):
            for r in range(nr):
                T=cross[r]@S@cross[r].transpose(0,2,1)
                G0=At[r]-(T.sum(0)-T[r])
                lam,E=np.linalg.eigh(G0)
                V[r]=E[:,-d:]*np.sqrt(np.maximum(lam[-d:],0.))
                S[r]=V[r]@V[r].T
            if it not in (0,4,23):continue
            val=(Q@V).transpose(0,2,1).reshape(nr*d,-1)
            err=np.linalg.norm(val.T@val-target)
            print('fixed',src,c,it,err*1e3,flush=True)
            records.append(dict(c=c,it=it,fixed=err))
        F=np.concatenate([H,np.linalg.solve(R,V)],axis=2)
        D=np.zeros((nr,c));D[:,0]=OO[:,0]
        nrw,no=spin(F,D,W,135)
        actual=makeY(U,nrw)
        report=metrics(A-unpack(no.ravel()@actual),G,nrw,no,rows,np.linalg.norm(actual.T@actual-M))
        assert abs(report['error_2']-err)<1e-10
        print(c,'polar',report,flush=True)
        dest=Path(src+'c'+str(c)+'.npz')
        np.savez(dest,**{**z,'W':nrw,'H2_I':no+nrw.sum(1)})
        records[-1].update(polar=report,sha256=sha256(dest.read_bytes()).hexdigest())
        Path(src+'-copies.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2:])))
