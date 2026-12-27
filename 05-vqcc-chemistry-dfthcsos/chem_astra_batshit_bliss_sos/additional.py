# SPDX-License-Identifier: Apache-2.0
"""Independent pivoted-Cholesky starts on the PSD part of the checked target."""
from starts import stage
from qat import *
def cholesky(f,k):
    d=f['d'];P=f['p']
    pos=d>0.
    A=(P[:,pos]*d[pos])@P[:,pos].T
    D=np.diag(A).copy()
    Z=np.zeros((len(D),k))
    for j in range(k):
        x=D.argmax()
        assert D[x]>1.e-12
        z=A[:,x]-Z[:,:j]@Z[x,:j]
        Z[:,j]=z/np.sqrt(D[x])
        D-=Z[:,j]**2
    return Z
def experiment():
    print(t.__version__,t.cuda.get_device_name())
    f=np.load('reference.npz')
    mat=f['v']
    Z=cholesky(f,560)
    for r,b,c,s,name in ((7,150,56,143,'chol7'),(8,150,56,227,'chol8'),(9,127,45,331,'chol9'),(10,150,56,431,'chol10')):
        if '--resume' in sys.argv and Path(name+'.npz').exists():continue
        print(name,r,b,c,s,flush=True)
        print('Cholesky only',np.linalg.norm(Z[:,:r*c]@Z[:,:r*c].T-mat),flush=True)
        u,w=seed(dict(v=mat,p=Z,d=np.ones(Z.shape[1])),r,b,c,s)
        F=Fit(mat,w.shape)
        x=train(F,asvec(gpu(u),gpu(w)),steps=3600,hist=9,eps=.0015,report=1200)
        save(F,x,name)
        d=np.load(name+'.npz')
        v=buildX(d['u'].astype(float),d['w'].astype(float))
        print(name,'continuous FP64',np.linalg.norm(v.T@v-mat),flush=True)
        del d,v,u,w,F,x
        t.cuda.empty_cache()
    for b in (6,7,8):trial('chol10','chol10_b'+str(b),b,False,85,340,6.e-8)
if __name__=='__main__':experiment()
