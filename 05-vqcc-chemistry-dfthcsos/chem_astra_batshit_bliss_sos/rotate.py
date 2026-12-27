# SPDX-License-Identifier: Apache-2.0
"""Orthogonal rotations in each copy space. All input tables are kept exactly fixed."""
from metrics import *
from scipy.linalg import solve as lsolve
def norm2(y):
    return float(.25*np.sum(np.sum(abs(y),axis=0)**2))
def polar(x):
    l,_,rt=np.linalg.svd(x,full_matrices=False)
    return l@rt
def adjust(y,rounds):
    # Try sparse varimax and partial nonnegative alignments, then
    # optimize the actual L1 using the Lie algebra of the orthogonal group.
    Y=y.copy()
    Y[-1]*=-1
    Y=Y*np.sign(Y[-1])[None,:]
    best=Y.copy();refval=norm2(Y)
    for it in range(max(4,rounds//5)):
        goal=np.maximum(Y,0.)
        Y=yarr=Y@polar(Y.T@goal)
        if norm2(Y)<norm2(best):best=Y.copy()
    Y=best.copy()
    for it in range(max(4,rounds//4)):
        t=Y[:-1]
        Y=Y@polar(t.T@(t*t*t))
        if norm2(Y)<norm2(best):best=Y.copy()
    Y=best.copy()
    Id=np.eye(y.shape[1])
    step=.03
    for tol in (2e-3,3e-4,2e-5,1e-6):
        def soft(y):
            return .25*(np.sqrt(y*y+tol*tol).sum(0)**2).sum()
        for it in range(rounds//4):
            smooth=np.sqrt(Y*Y+tol*tol)
            grad=.5*Y/smooth*smooth.sum(0,keepdims=True)
            L=Y.T@grad
            A=(L-L.T)*.5
            old=soft(Y)
            for _ in range(13):
                new=Y@np.linalg.solve(Id+.5*step*A,Id-.5*step*A)
                if soft(new)<old:
                    Y=new;step=min(step*1.35,.2)
                    if norm2(Y)<norm2(best):best=Y.copy()
                    break
                step*=.4
            else:break
        step=max(step,.0001)
    best[-1]*=-1
    return best
def rotate(path,bro,rounds=120):
    z=dict(np.load(path+'.npz'))
    prior=diagnose(z,bro)
    Y=np.concatenate([z['W'],z['H2_I'][:,None,:]],1)
    before=Y@Y.transpose(0,2,1)
    for k in range(len(Y)):
        raw=norm2(Y[k])
        Y[k]=adjust(Y[k],rounds)
        print(path,k,raw,'->',norm2(Y[k]),flush=True)
    err=np.max(abs(before-Y@Y.transpose(0,2,1)))
    assert err<1.e-10
    z.update(W=Y[:,:-1],H2_I=Y[:,-1])
    result=diagnose(z,bro)
    for key in ('error_1','error_2','E_gap'):assert abs(result[key]-prior[key])<1.e-8
    assert result['Lambda']<=prior['Lambda']+1.e-9
    result.update(initial_Lambda=prior['Lambda'],gram_drift=err)
    out=path+'-gauge'
    np.savez(out,**z)
    print(out,result,flush=True)
    write(out+'.json',result)
if __name__=='__main__':
    for s in sys.argv[1:]:
        a,b,d=s.split(':')
        rotate(a,int(b),int(d))
