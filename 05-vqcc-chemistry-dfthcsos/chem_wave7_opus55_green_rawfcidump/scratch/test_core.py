import os, sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch, time
from common import load_reference, decode
from core import Core, encode, decode_np, factor_index, metrics_exact
ref = load_reference("work/reference.npz")
p = np.load(r"../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
th = np.pi*words/64.0
u1 = decode(words/64.0, edges); u2 = decode_np(th, edges)
print("closed-form vs official decode max diff", np.abs(u1-u2).max())
th2 = encode(u1, edges); u3 = decode_np(th2, edges)
print("encode roundtrip max diff", np.abs(np.abs(u3)-np.abs(u1)).max(), np.abs(u3-u1).max())
core = Core(ref, edges)
tt = torch.tensor(th, device="cuda")
u4 = core.decode(tt).cpu().numpy(); print("torch decode diff", np.abs(u4-u1).max())
w = p["W"].astype(np.float64); Wid = p["H2_I"] - w.sum(1)
m = metrics_exact(u1, w, Wid, ref); print(m)
# official
R_, D_ = __import__("common").official_modules()
off = D_.evaluate_dfthc_angle_words(words, w, Wid, ref["S"], float(ref["beta_1"]), {"oei":ref["oei"], "tei":None} if False else None, brot=7, tree_edges=edges, energy_upper=-22140.27335) if False else None
# e2 on GPU fp32 / fp64
uu = core.decode(tt)[76:].reshape(9,127,76)
for dt in (torch.float32, torch.float64):
    Pk = core.pack(uu.to(dt)); X = core.xmat(Pk, torch.tensor(w, device="cuda", dtype=dt))
    torch.cuda.synchronize(); t=time.time()
    for _ in range(10): e = core.e2sq(X)
    torch.cuda.synchronize(); print(dt, "e2", float(e.sqrt()), "time/eval ms", (time.time()-t)*100)
