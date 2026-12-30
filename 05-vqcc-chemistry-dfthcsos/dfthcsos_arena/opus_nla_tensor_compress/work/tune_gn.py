from newton import *; from block_err import *
e=Engine(); R,B,C=18,50,18
U0,w0=init_base(e,R,B,C)
for rel in (1e-5,1e-4,1e-3,1e-2,1e-1):
    U,w,err,info=tr_newton(e,U0,w0,maxouter=10**6,maxcg=300,tmax=45,log=10**9,rel=rel,gn_until=1e-9,tol=1e-9)
    print("GN rel",rel,"err %.5f"%err,info,flush=True)
U,w,err,it,t=optimise(e,U0,w0,maxit=10**6,tmax=45,log=10**9,verbose=False)
print("LBFGS err %.5f it %d"%(err,it))
