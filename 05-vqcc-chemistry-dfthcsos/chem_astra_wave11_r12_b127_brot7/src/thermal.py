# SPDX-License-Identifier: Apache-2.0
"""Reversible sensitivity homotopy. The discrete proposals use a continuous shadow."""
from continuation import *
from weights import prune,cuts,refit
def cool(M,D,q,W,E,tag,nsteps=43,inner=120,knee=.3,price=6.e-7,steep=8.,pre=600,tilt=.00212,seed=0):
    Dn=D/np.linalg.norm(D)
    target=M+tilt*np.outer(Dn,Dn)
    q=q.copy()
    # Canonicalize signed subtrees before interpolation, without
    # discarding angles on vanishing branches.
    q=(q+64)%128-64
    F=PathFit(target,W.shape,E,'sin',price,1.e-10)
    x=asvec(gpu(q*unit),gpu(W))
    fn=solver(F,x,hist=15,eps=.00013)
    start=time.monotonic();rec=[]
    ramps=np.r_[np.geomspace(knee,.0011,nsteps),.0005,.0002,.00001]
    for k,tau in enumerate(ramps):
        a,w=F.split(x)
        _,_,mass,mu=F.stiffness(x)
        sen=mass*mu.sqrt()
        ratio=(sen/tau).clamp(max=30.)
        h=(.01*ratio**steep).clamp(min=1e-8,max=4.)
        if k==len(ramps)-1:h.fill_(48)
        F.penalty_set(h,sen)
        x=fn(x,pre if k==0 else inner)
        if k%6==0 or k==len(ramps)-1:
            val=float(F.value_grad(x)[2].sqrt()*1000)
            a,w=F.split(x)
            snapped=float(F.value_grad(asvec((a/unit).round()*unit,w))[2].sqrt()*1000)
            rec.append([k,val,snapped,round(time.monotonic()-start,2)])
            print(tag,rec[-1],flush=True)
    a,w=F.split(x)
    q2=np.rint(cpu(a).astype(float)/unit).astype(np.int64)%128
    W2=refit(q2,cpu(w).astype(float),E,target,1100,price)
    grid_save(tag,q2,W2,E,M,shadow=rec,changed=int(np.sum((q%128)!=q2)))
    return q2,W2
def experiment(arg):
    M,A,G,D=reference()
    src,dst,num,inner,knee,price,steep,pre=arg.split(':')
    q,W,E=load_grid(src)
    cool(M,D,q,W,E,dst,int(num),int(inner),float(knee),float(price),float(steep),int(pre))
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        experiment(arg)
        clear()
