# Analysis only (NOT a build input): statistics of the external public table, to understand feasibility.
import os
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
import sys, numpy as np
sys.path.insert(0, r"D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_wave6_opus55_sos_physics/code")
import ref as R
p = np.load(r"D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_8_127_50/public.npz")
print({k: (p[k].shape, p[k].dtype) for k in p.files})
edges = p["tree_edges"]; words = p["angle_words"]
print("edges", edges[:20].tolist())
# tree stats
from collections import defaultdict
ch = defaultdict(list); par = {}
for k,(a,b) in enumerate(edges): ch[int(a)].append(int(b)); par[int(b)] = int(a)
depth = {0:0}
for a,b in edges: depth[int(b)] = depth[int(a)]+1
print("max depth", max(depth.values()), "mean depth", np.mean(list(depth.values())))
print("arity hist", np.bincount([len(ch[i]) for i in range(76)]))
w = words.astype(int)
print("words shape", w.shape, "brot? max", w.max())
vals, cnt = np.unique(w, return_counts=True)
top = np.argsort(-cnt)[:12]
print("most common words", [(int(vals[i]), int(cnt[i])) for i in top])
u_all = R.decode(w/64.0, edges)
ref = R.load()
wt, Wid, _, _ = R.load_submission(r"D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_8_127_50/public.npz")
m = R.metrics(u_all, wt, Wid, ref, detail=True)
print({k: m[k] for k in ("error_1","error_2","Lambda","Lambda_1","Lambda_2","E_gap","lambda_eff")})
lam = m["lam"]; print("h1' eigen range", lam.min(), lam.max(), "npos", (lam>0).sum(), "sum pos", lam[lam>0].sum())
# incoming amplitudes per angle
v = np.zeros((u_all.shape[0],76)); v[:,0]=1
amp = np.zeros(w.shape)
for k,(a,b) in enumerate(edges):
    amp[:,k] = np.abs(v[:,a])
    th = np.pi*w[:,k]/64.0
    pv = v[:,a].copy(); cv = v[:,b].copy()
    v[:,a] = np.cos(th)*pv - np.sin(th)*cv; v[:,b] = np.sin(th)*pv + np.cos(th)*cv
print("dead words (amp<1e-9):", (amp<1e-9).sum(), "of", amp.size)
print("sum amp^2 per row: mean", (amp**2).sum(1).mean(), "one-body rows mean", (amp[:76]**2).sum(1).mean())
# per-column mean amp^2
print("col mean amp^2 first 10", np.round((amp**2).mean(0)[:10],3), "last 10", np.round((amp**2).mean(0)[-10:],3))
# weights sign
print("w>=0 frac", (wt>=0).mean(), "w==0 frac", (wt==0).mean(), "W range", Wid.min(), Wid.max())
t = wt.sum(1)
print("s = -W/t stats", np.percentile(-Wid/t, [0,10,50,90,100]))
# one-body rows: how close to standard basis?
ob = u_all[:76]
print("one-body max |comp| per row mean", np.abs(ob).max(1).mean())
# u sparsity
u2 = u_all[76:]
print("two-body: frac |u|<1e-3", (np.abs(u2)<1e-3).mean(), "participation ratio mean", (1/(u2**4).sum(1)).mean())
# LSB structure
lsb = w & 1
print("LSB ones frac", lsb.mean())
np.save("pub_amp.npy", amp)
