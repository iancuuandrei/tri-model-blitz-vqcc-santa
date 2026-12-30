from joint import *
e=Engine(); U,w,W=load("t3.npz"); R,B,C=w.shape; j=Joint(e,R,B,C,eps_w=2e-4,eps_h=5e-3); s=torch.cuda.synchronize
def tm(name,f,n=40):
    f(); s(); t=time.perf_counter()
    for _ in range(n): f()
    s(); print("%-28s %.2f ms"%(name,(time.perf_counter()-t)/n*1e3))
tm("err_fg",lambda:e.err_fg(U,w)); tm("err value only",lambda:e.err_fg(U,w,False))
Ua=U.reshape(-1,N); tm("  phi",lambda:e.phi(Ua)); V=torch.randn(C,P,device="cuda"); E=torch.randn(P,P,device="cuda"); tm("  addmm E",lambda:torch.addmm(e.G,V.T,V,beta=-1.0)); tm("  V@E",lambda:V@E)
gp=torch.randn(R*B,P,device="cuda"); tm("  unpack",lambda:gp.index_select(1,e.unp).mul_(e.fac)); tm("  vecnorm f64",lambda:float(torch.linalg.vector_norm(E,dtype=F64)))
tm("lam_parts",lambda:e.lam_parts(U,w,W,1e-4,1e-3)); q=e.lam_parts(U,w,W,1e-4,1e-3); tm("lam_grad",lambda:e.lam_grad(q,1.,1.))
A=np.random.randn(76,76); A=A+A.T; tm("  np eigh",lambda:np.linalg.eigh(A))
tm("raw total",lambda:j.raw(U,w,W))
n=j.pk.n; o=LBFGS(n,30); x=torch.randn(n,device="cuda")
for _ in range(31): v=torch.randn(n,device="cuda"); o.push(v,v+0.1*torch.randn(n,device="cuda"))
tm("lbfgs dir",lambda:o.direction(x)); y=torch.randn(n,device="cuda"); tm("lbfgs push",lambda:o.push(y,y*1.1))
sc=j.scaling(U,w,W); x0=j.pk.pack(U,w,W); cnt=[0]
def fun(yv):
    cnt[0]+=1; Z,w_,W_=j.pk.unpack(x0+sc*yv); nrm=Z.norm(dim=2,keepdim=True); U_=Z/nrm; F,gU,gw,gW=j.raw(U_,w_,W_); return F,sc*j.pk.pack(tangent(U_,nrm,gU),gw,gW)
t=time.time(); _,F,info=minimize(fun,torch.zeros_like(x0),maxit=100,m=30); print("100 LBFGS its: %.2fs, nfev %d"%(time.time()-t,info["nfev"]))
