# SPDX-License-Identifier: Apache-2.0
"""Exact compressed re-fit at fixed absorbed one-body matrix and offset norm."""
from deflate import *
from scipy.optimize import minimize
def invroot(A,eps):
    d,V=np.linalg.eigh(A)
    return (V*(1./np.sqrt(d+eps))[:,None,:])@V.transpose(0,2,1)
def runfit(src,c):
    z=dict(np.load(src+'-measured.npz',allow_pickle=False))
    U=z['U'];old=z['W']
    inp=np.load(src+'-c'+str(c)+'.npz')
    W=inp['W'];O=inp['O']
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    R,B,C=W.shape
    P=U[:,:,i]*U[:,:,j]*fac
    PP=P.reshape(R*B,-1)
    K=(PP@PP.T).reshape(R,B,R,B).transpose(0,2,1,3).copy()
    D=old@old.transpose(0,2,1)
    Y=makeY(U,old)
    E=Y.T@Y-M
    Z=(P@E)@P.transpose(0,2,1)
    p=O/np.linalg.norm(O,axis=1,keepdims=True)
    mask=np.eye(c)[None]-p[:,:,None]*p[:,None,:]
    J=K[np.arange(R),np.arange(R)]
    left=invroot(J,.012)
    right=mask@invroot(mask@W.transpose(0,2,1)@J@W@mask,.00065)@mask
    def transform(A):return left@A.reshape(W.shape)@right
    stats=[]
    start=time.monotonic();best=1.e10
    q=SpinFreeData_V1(R,B,C,n,10,8)
    oq=q.outer_state_prep_qubit_cost();iq=q.inner_state_prep_qubit_cost()
    Q=oq['persistent']+iq['persistent']+48+max(oq['temporary'],iq['temporary'])
    T=q.outer_state_prep()+q.inner_state_prep()+q.givens_rotations()
    V=math.reconstruct_u_vectors(z['angle_words'][:76]/128,z['tree_edges'])
    for kappa in [3.8e-7,7.0e-7,9.5e-7,1.16e-6,1.34e-6]:
        def fg(x):
            w=W+transform(x)
            diff=w@w.transpose(0,2,1)-D
            response=(K@diff[None]@K.transpose(0,1,3,2)).sum(1)
            grad=(response+Z)@w
            loss=.25*((response+2*Z)*diff).sum()
            tau=1.e-6
            aw=np.sqrt(w*w+tau*tau)
            s=w.sum(1,keepdims=True)+O[:,None,:]
            ab=np.sqrt(s*s+tau*tau)
            amount=aw.sum(1,keepdims=True)+ab
            pen=(amount**2).sum()/4.
            add=.5*kappa*amount*(w/aw+s/ab)
            return (loss+kappa*pen)*1e6,transform(grad+add).ravel()*1e6
        opt=minimize(fg,np.zeros(W.size),jac=True,method='L-BFGS-B',options=dict(maxiter=640,maxcor=14,ftol=1.e-14))
        W=W+transform(opt.x)
        Y=makeY(U,W)
        H=A-unpack(O.ravel()@Y)
        rec=metrics(H,G,W,O,V,np.linalg.norm(Y.T@Y-M))
        rec.update(mu=kappa,steps=int(opt.nit),T=int(T),Q=int(Q),score_if_valid=float(rec['lambda_eff']*Q*(T+2*4693)))
        print(c,kappa,rec,round(time.monotonic()-start,1),flush=True)
        stats.append(rec)
        if rec['error_2']<.01997 and rec['pass_metrics'] and rec['score_if_valid']<best:
            best=rec['score_if_valid']
            z['W']=W;z['H2_I']=O+W.sum(1)
            np.savez(src+'-v'+str(c)+'-measured.npz',**z)
        Path(src+'-v'+str(c)+'.json').write_text(json.dumps(stats,indent=2))
        if rec['error_2']>.02004:break
if __name__=='__main__':runfit(sys.argv[1],int(sys.argv[2]))

