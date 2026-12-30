from newton import *; from thc_init import *
e=Engine(); L=g_factor(e); Lt=torch.tensor(L[:,:700].copy(),dtype=F64,device="cuda"); pool=pool_vectors(e,L)
A=436; U=pivoted_select(e,Lt,pool,A); w=core_fit(e,U,A)
U,w=U.view(1,A,N).float(),w.view(1,A,A).float()
for gnu in (1e-9,0.0):
    for rel in (1e-4,1e-3,1e-2,1e-1):
        U1,w1,err,info=tr_newton(e,U,w,maxouter=4000,maxcg=250,tmax=25,log=10**9,rel=rel,gn_until=gnu)
        print("gn" if gnu>0 else "full","rel",rel,"err %.5f"%err,info,flush=True)
