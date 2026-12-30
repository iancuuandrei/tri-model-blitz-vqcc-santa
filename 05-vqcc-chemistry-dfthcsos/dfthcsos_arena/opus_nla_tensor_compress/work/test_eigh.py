import os, sys
nt=sys.argv[1]
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]=nt
import time, numpy as np, torch
torch.set_num_threads(int(nt))
rng=np.random.default_rng(0); A=rng.normal(size=(76,76)); A=A+A.T
def tm(f,n=200):
    f(); ts=[]
    for _ in range(n):
        t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    ts=np.array(ts)*1e3; return "med %.2f mean %.2f p90 %.2f ms"%(np.median(ts),ts.mean(),np.percentile(ts,90))
print("threads",nt)
print("np eigh f64", tm(lambda: np.linalg.eigh(A)))
A32=A.astype(np.float32); print("np eigh f32", tm(lambda: np.linalg.eigh(A32)))
T=torch.tensor(A); print("torch cpu eigh f64", tm(lambda: torch.linalg.eigh(T)))
G=T.cuda()
def g():
    r=torch.linalg.eigh(G); torch.cuda.synchronize()
print("torch gpu eigh f64", tm(g,60))
def tr(): return G.cpu().numpy()
print("gpu->cpu 76x76", tm(tr))
M=torch.randn(432,76,dtype=torch.float64,device="cuda")
def h():
    r=(M.T@M).cpu()
print("gpu matmul+cpu", tm(h))
