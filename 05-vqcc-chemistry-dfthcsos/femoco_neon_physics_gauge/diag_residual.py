import os
os.environ["OMP_NUM_THREADS"] = "3"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ref = np.load(HERE / "ref_femoco.npz")
G = ref["G_target"]
r, c, sc = ref["rows"], ref["cols"], ref["scale_pair"]

for name in ("fadam_R9_B127_C45_deep.npz", "fadam_R8_B127_C54_deep.npz"):
    p = HERE / "nuc_runs" / name
    if not p.exists():
        continue
    ck = np.load(p)
    U, w = ck["U"].astype(np.float64), ck["w"].astype(np.float64)
    R, B, C = w.shape
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    Phi = U[..., r] * U[..., c] * sc
    X = np.einsum("rbc,rbp->rcp", w, Phi).reshape(-1, len(r))
    E = X.T @ X - G
    ev = np.linalg.eigvalsh(E)
    e2 = float(np.linalg.norm(E))
    wn = np.linalg.norm(w, axis=2)
    sv = [np.linalg.svd(X[i * C : (i + 1) * C], compute_uv=False) for i in range(R)]
    dups = sum(int(((np.abs(U[i] @ U[i].T) - np.eye(B)) > 0.99).sum() // 2) for i in range(R))
    neg_ev = np.sort(ev)[:8]
    pos_ev = np.sort(ev)[-8:][::-1]
    abs_ev = np.sort(np.abs(ev))[::-1]
    top20 = np.sqrt((abs_ev[:20] ** 2).sum()) / e2
    top50 = np.sqrt((abs_ev[:50] ** 2).sum()) / e2
    top200 = np.sqrt((abs_ev[:200] ** 2).sum()) / e2
    # Check effective rank of each group's orbital support
    orb_m = (U ** 2).mean(axis=1)
    eff_o = 1.0 / (orb_m ** 2).sum(axis=1)
    print(f"=== {name} ({R},{B},{C}) e2={1e3*e2:.3f} mHa ===")
    print(f"  w_norm: min={wn.min():.5f} p5={np.percentile(wn,5):.5f} med={np.median(wn):.4f} max={wn.max():.3f} | dups(>0.99)={dups}")
    print(f"  X_r min_sv={[round(float(s[-1]), 5) for s in sv]}")
    print(f"  per-group eff_orbs: min={eff_o.min():.1f} med={np.median(eff_o):.1f} max={eff_o.max():.1f}")
    print(f"  E top5 neg(mHa)={np.round(1e3*neg_ev[:5], 3)} | top5 pos={np.round(1e3*pos_ev[:5], 3)}")
    print(f"  E energy frac: top20={top20:.3f}, top50={top50:.3f}, top200={top200:.3f}")
