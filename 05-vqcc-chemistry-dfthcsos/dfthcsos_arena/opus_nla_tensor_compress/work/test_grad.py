# finite-difference check of all analytic gradients + baseline metric check + timing
import time, math, numpy as np, torch
from core import *
torch.manual_seed(0)
e = Engine("cuda", F64)
R,B,C = 6, 14, 12
pk = Packer(R,B,C)
U = torch.randn(R,B,N,dtype=F64,device="cuda"); w = 0.1*torch.randn(R,B,C,dtype=F64,device="cuda"); W = torch.randn(R,C,dtype=F64,device="cuda")
x = pk.pack(U,w,W)
def f(x, eps_w=1e-2, eps_h=1e-2, cL=0.7, cE=1.3, ce=0.9):
    Z,w,W = pk.unpack(x); nrm = Z.norm(dim=2,keepdim=True); U = Z/nrm
    e2,gU,gw = e.err_fg(U,w)
    q = e.lam_parts(U,w,W,eps_w,eps_h); a,b,c = e.lam_grad(q,cL,cE)
    F = ce*float(e2)+cL*q["Lam"]+cE*q["egap"]
    return F, pk.pack(tangent(U,nrm,ce*gU+a), ce*gw+b, c)
F,g = f(x)
for part,(i,j) in dict(U=(0,pk.nu),w=(pk.nu,pk.nu+pk.nw),W=(pk.nu+pk.nw,pk.n)).items():
    d = torch.zeros_like(x); d[i:j] = torch.randn(j-i,dtype=F64,device="cuda")
    h = 1e-6
    fd = (f(x+h*d)[0]-f(x-h*d)[0])/(2*h); an = float(g@d)
    print(f"grad check {part}: fd={fd:.8e} analytic={an:.8e} rel={abs(fd-an)/abs(an):.1e}")
U,w,W = load(BASELINE,"cuda",F64)
print("baseline f64 GPU:", e.metrics(U,w,W))
e32 = Engine("cuda", torch.float32)
print("baseline f32 GPU:", e32.metrics(U,w,W))
for (R,B,C) in [(24,18,18),(18,24,18),(1,436,436),(32,28,18)]:
    U = torch.randn(R,B,N,device="cuda"); U/=U.norm(dim=2,keepdim=True); w = 0.1*torch.randn(R,B,C,device="cuda"); W=torch.randn(R,C,device="cuda")
    for eng,lab,n in ((e32,"f32",50),(e,"f64",4)):
        eng.err_fg(U,w); torch.cuda.synchronize(); t=time.time()
        for _ in range(n): v=eng.err_fg(U,w)
        torch.cuda.synchronize(); print((R,B,C),lab,"err_fg ms: %.2f"%((time.time()-t)/n*1e3))
    t=time.time()
    for _ in range(50): q=e32.lam_parts(U,w,W,1e-3,1e-3); e32.lam_grad(q,1.,1.)
    torch.cuda.synchronize(); print("   lam_fg ms: %.2f"%((time.time()-t)/50*1e3))
print("peak MB", torch.cuda.max_memory_allocated()/1e6)
