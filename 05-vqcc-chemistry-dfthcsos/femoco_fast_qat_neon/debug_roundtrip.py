import math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from femoco_fast import balanced_depth7_tree, decode_batch_fast
from gpu_qat_crack import (
    DEV, GpuTarget, decode_depth7_torch, encode_signed_gauge,
    encode_gauge_a, priority_perm, signed_theta_to_words
)

eigh = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/moonshot_dfthcsos/femoco_eigh.npz")
G = np.ascontiguousarray(eigh["G_target"], dtype=np.float64)
tgt = GpuTarget(G)

z = np.load(HERE / "checkpoints/R8_B127_C54_baseline_priority_signed_s0_cont.npz")
U_c, w_c, edges, perm = z["U"], z["w"], z["tree_edges"], z["perm"]
print("Loaded cont ckpt: e2 =", tgt.exact_error2(torch.tensor(U_c, device=DEV), torch.tensor(w_c, device=DEV)) * 1e3, "mHa")

# Check encode_signed_gauge + decode_depth7_torch roundtrip!
R, B, C = w_c.shape
th_s, dc_s = encode_signed_gauge(U_c.reshape(R * B, 76), edges)
inv_perm_t = torch.tensor(np.argsort(perm), dtype=torch.long, device=DEV)
U_rec_torch = decode_depth7_torch(torch.tensor(th_s, dtype=torch.float64, device=DEV), inv_perm_t).cpu().numpy().reshape(R, B, 76)
# Compare u u^T (sign invariant)!
dot_abs = np.abs(np.sum(U_c * U_rec_torch, axis=2))
print(f"Signed roundtrip min |u.u_rec| = {dot_abs.min():.12f}, e2_rec = {tgt.exact_error2(torch.tensor(U_rec_torch, device=DEV), torch.tensor(w_c, device=DEV))*1e3:.4f} mHa")

# Check clipped roundtrip!
th_lo, th_hi = -0.5 * math.pi, 31.0 / 64.0 * math.pi
th_cl = np.clip(th_s, th_lo, th_hi)
U_rec_cl = decode_depth7_torch(torch.tensor(th_cl, dtype=torch.float64, device=DEV), inv_perm_t).cpu().numpy().reshape(R, B, 76)
print(f"Signed clipped   e2_cl  = {tgt.exact_error2(torch.tensor(U_rec_cl, device=DEV), torch.tensor(w_c, device=DEV))*1e3:.4f} mHa")

# Check official reconstruct_u_vectors vs decode_depth7_torch!
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
U_off = reconstruct_u_vectors(th_s / math.pi, edges).reshape(R, B, 76)
print(f"decode_depth7_torch vs official reconstruct_u_vectors max diff = {np.max(np.abs(U_rec_torch - U_off)):.3e}")
print(f"e2_off = {tgt.exact_error2(torch.tensor(U_off, device=DEV), torch.tensor(w_c, device=DEV))*1e3:.4f} mHa")
