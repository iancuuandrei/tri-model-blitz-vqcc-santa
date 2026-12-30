from joint import *
e=Engine(); U,w,W=load("t3.npz"); R,B,C=w.shape; s=torch.cuda.synchronize
def tm(name,f,n=60):
    f(); s(); ts=[]
    for _ in range(n):
        t=time.perf_counter(); f(); s(); ts.append(time.perf_counter()-t)
    print("%-34s med %.3f  mean %.3f ms"%(name,np.median(ts)*1e3,np.mean(ts)*1e3))
Wd=W.double(); Ua=U.reshape(-1,N).double(); al=torch.randn(R*B,1,dtype=F64,device="cuda")
tm("noop sync",lambda:None)
tm("small op",lambda:Wd+1)
tm("bmm(w,W)",lambda:torch.bmm(w,W.unsqueeze(2)))
tm("Ua.T@(al*Ua) f64",lambda:Ua.T@(al*Ua))
tm("w.sum(1,f64)",lambda:w.sum(1,dtype=F64))
tm("sqrt(w*w+eps)",lambda:torch.sqrt(w*w+1e-8))
tm("aw.sum(1,f64)",lambda:w.sum(1,dtype=F64))
h=torch.randn(76,76,dtype=F64,device="cuda")
tm(".cpu().numpy()",lambda:h.cpu().numpy())
tm("cat+cpu",lambda:torch.cat([h.reshape(-1),h[0,:1],h[0,:1]]).cpu().numpy())
A=np.random.randn(76,76); A=A+A.T
tm("np eigh",lambda:np.linalg.eigh(A))
tm("np QDQ^T",lambda:(A*A[0])@A.T)
tm("torch.tensor->gpu f64",lambda:torch.tensor(A,dtype=F64,device="cuda"))
tm("lam_parts",lambda:e.lam_parts(U,w,W,1e-4,1e-3))
