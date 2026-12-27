import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import math, sys, time
from pathlib import Path
import numpy as np

STRIKE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE))
import cotrain_femoco_sota as cs

ctx = cs.load_femoco_ctx()
z = np.load(STRIKE / "run_8_127_54" / "cont_ckpt.npz", allow_pickle=False)
V = z["V"].copy()
W = z["W"].copy()
q = np.sqrt(np.maximum(W, 1e-10)).copy()
R, B, C = W.shape
N, NP = cs.N, cs.NP
TRIL_R, TRIL_C, PACKW, INV_PACKW = cs.TRIL_R, cs.TRIL_C, cs.PACKW, cs.INV_PACKW

r_M = 550
ev = ctx["evals_desc"][:r_M]
L64 = np.ascontiguousarray(ctx["evecs_desc"][:, :r_M] * np.sqrt(np.maximum(ev, 0.0))[None, :], dtype=np.float64)
L32 = np.ascontiguousarray(L64, dtype=np.float32)
L32_T = np.ascontiguousarray(L32.T)
normL2 = float(np.sum(np.maximum(ev, 0.0) ** 2))
pw32 = PACKW.astype(np.float32)
inv_pw32 = INV_PACKW.astype(np.float32)
st = {}


def recenter(exact=False):
    global V, q
    nrm = np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
    V = V / nrm
    q = q * nrm
    Wref = q * q
    P0 = V[:, :, TRIL_R] * V[:, :, TRIL_C] * PACKW[None, None, :]
    X0 = np.matmul(Wref.transpose(0, 2, 1), P0)
    Xf = X0.reshape(R * C, NP)
    A0 = Xf @ L64
    G0 = Xf @ Xf.T
    f0 = normL2 - 2.0 * float(np.sum(A0 * A0)) + float(np.sum(G0 * G0))
    gX0 = 4.0 * (G0 @ Xf - A0 @ L64.T)
    Kmat = np.matmul(X0, X0.transpose(0, 2, 1))
    z2 = np.einsum("rbc,rcd,rbd->rb", Wref, Kmat, Wref, optimize=True)
    x2 = np.einsum("rcp,rcp->rc", X0, X0)
    st.update(
        V0=V.copy(), W0=Wref.copy(), V0f=V.astype(np.float32), W0f=Wref.astype(np.float32),
        P0f=P0.astype(np.float32), X0f=Xf.astype(np.float32), X0f_T=np.ascontiguousarray(Xf.astype(np.float32).T),
        A0=A0, G0=G0, G0f=G0.astype(np.float32), gX0f=gX0.astype(np.float32), f0=f0, z2=z2, x2=x2,
    )
    if exact:
        return float(np.linalg.norm(ctx["M"] - Xf.T @ Xf))
    return math.sqrt(max(f0, 0.0))


def eval_fg(Vc, qc):
    dv = (Vc - st["V0"]).astype(np.float32)
    v0f = st["V0f"]
    dP = (dv[:, :, TRIL_R] * v0f[:, :, TRIL_C] + v0f[:, :, TRIL_R] * dv[:, :, TRIL_C] + dv[:, :, TRIL_R] * dv[:, :, TRIL_C]) * pw32[None, None, :]
    Wcur = qc * qc
    dW = (Wcur - st["W0"]).astype(np.float32)
    Wtot = st["W0f"] + dW
    dX = (np.matmul(dW.transpose(0, 2, 1), st["P0f"]) + np.matmul(Wtot.transpose(0, 2, 1), dP)).reshape(R * C, NP)
    dA = dX @ L32
    Bm = dX @ st["X0f_T"]
    dG = Bm + Bm.T + (dX @ dX.T)
    dA64 = dA.astype(np.float64)
    dG64 = dG.astype(np.float64)
    df = -2.0 * (2.0 * float(np.sum(st["A0"] * dA64)) + float(np.sum(dA64 * dA64))) + (
        2.0 * float(np.sum(st["G0"] * dG64)) + float(np.sum(dG64 * dG64))
    )
    f = st["f0"] + df
    Xcur = st["X0f"] + dX
    gX = (st["gX0f"] + np.float32(4.0) * (st["G0f"] @ dX + dG @ Xcur - dA @ L32_T)).reshape(R, C, NP)
    Pcur = st["P0f"] + dP
    gw = np.matmul(Pcur, gX.transpose(0, 2, 1)).astype(np.float64)
    gq = 2.0 * qc * gw
    Hs = np.matmul(Wtot, gX) * inv_pw32[None, None, :]
    Hm = np.zeros((R * B, N, N), dtype=np.float32)
    Hs_f = Hs.reshape(R * B, NP)
    Hm[:, TRIL_R, TRIL_C] = Hs_f
    Hm[:, TRIL_C, TRIL_R] = Hs_f
    gV = (2.0 * np.matmul(Hm, Vc.reshape(R * B, N, 1).astype(np.float32))[..., 0]).reshape(R, B, N).astype(np.float64)
    return f, np.concatenate([gV.ravel(), gq.ravel()])


e0 = recenter(exact=True)
t0 = time.time()
for _ in range(20):
    f, g = eval_fg(V, q)
dt = (time.time() - t0) / 20.0
print(f"[BENCH-F32-DIFF] init={1e3*e0:.3f} mHa | eval_fg={dt*1e3:.1f} ms ({1.0/dt:.2f} eval/s)", flush=True)
