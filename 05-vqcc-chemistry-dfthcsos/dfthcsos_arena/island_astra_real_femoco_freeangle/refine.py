# SPDX-License-Identifier: Apache-2.0
"""Preconditioned proximal updates of the DF-THC coefficients."""
from model import *
from scipy.linalg.blas import dsyr2k

def refine(data,u,w,o,steps=6,penalty=1.e-7,verbose=True):
    # f = 1/4 ||X'X - V||^2. The exact gradient in each group is
    # P (X'X-V) X_r'. Use the two local Grams as the preconditioner.
    # This leaves every angle word fixed while adjusting the chemistry.
    p=fproj(u)
    g=p@p.transpose(0,2,1)
    left=np.linalg.inv(g+np.eye(g.shape[1])*.012)
    x=w.transpose(0,2,1)@p
    d=residual(data,x.reshape(-1,D))
    rr=np.sum(d*d)
    if verbose: print("refine initial",np.sqrt(rr),flush=True)
    stats=[]
    for step in range(steps):
        rx=(x.reshape(-1,D)@d).reshape(x.shape)
        gr=p@rx.transpose(0,2,1)
        local=x@x.transpose(0,2,1)
        pre=np.linalg.inv(local+np.eye(w.shape[-1])*(3.e-4*(.65**step)+2.e-5))
        dr=-(left@gr)@pre
        # A separable l1 proximal map, weighted by the local column one-norm.
        # Each iteration refits the copies without changing the fixed shift.
        damp=penalty*(abs(w).sum(1)+abs(o+w.sum(1)))[:,None,:]
        y=w+dr
        y=np.sign(y)*np.maximum(abs(y)-damp,0.)
        dr=y-w
        dx=dr.transpose(0,2,1)@p
        flat=dx.reshape(-1,D)
        tangent=dsyr2k(1.,x.reshape(-1,D).T,flat.T,lower=1)
        tangent+=np.tril(tangent,-1).T
        curvature=gram(flat)
        # Exact quartic coefficients of the full residual along this line.
        terms=np.array([rr,2*np.sum(d*tangent),
                        np.sum(tangent**2)+2*np.sum(d*curvature),
                        2*np.sum(tangent*curvature),np.sum(curvature**2)])
        roots=np.roots((terms[1:]*np.arange(1,5))[::-1])
        trials=[0.,1.]+[float(v.real) for v in roots if abs(v.imag)<1.e-10 and 0<v.real<1.6]
        alpha=min(trials,key=lambda t:np.polynomial.polynomial.polyval(t,terms))
        if alpha==0:break
        x+=alpha*dx
        w=w+alpha*dr
        d+=alpha*tangent+(alpha**2)*curvature
        rr=np.sum(d*d)
        stats.append(dict(step=step+1,alpha=alpha,error_2=float(np.sqrt(rr))))
        if verbose:print("refine",step+1,alpha,np.sqrt(rr),flush=True)
    return w,x.reshape(-1,D),d,stats

def run(c):
    from training import compress,tune_offset
    from search import adjust
    from quartets import signed
    data=get_data()
    with np.load("candidate.npz") as s:
        groups,rows=s["groups"],s["rows"]
        u=s["U"]
    w=data["w"][groups[:,None],rows]
    o=data["o"][groups]
    orig=data["u"][groups[:,None],rows]
    w,o,ranks=compress(orig,w,o,c,8.e-5)
    w,x,d,stats=refine(data,u,w,o,5)
    print("summary",c,summary(data,x,w,o),np.linalg.norm(d))
if __name__=="__main__":
    run(27)
