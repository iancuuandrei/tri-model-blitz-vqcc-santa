"""Newton-CG vs L-BFGS on identical starts (R=1, A=436) - time to a given error."""
from newton import *; from thc_init import *
e=Engine(); L=g_factor(e); Lt=torch.tensor(L[:,:700].copy(),dtype=F64,device="cuda"); pool=pool_vectors(e,L)
A=436; U=pivoted_select(e,Lt,pool,A); w=core_fit(e,U,A)
U,w=U.view(1,A,N).float(),w.view(1,A,A).float()
U1,w1,err,info=tr_newton(e,U,w,maxouter=400,maxcg=250,tmax=200,log=10)
print("newton from pool init",err,info,flush=True)
save(WS/"work"/"thcN_1_436_436.npz",U1,w1,torch.zeros(1,A))
