import sys, time, math
from pathlib import Path
import numpy as np

VERIFIERS = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers"
KICKMIX = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix"
for p in (KICKMIX, VERIFIERS):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, flush=True)

if torch.cuda.is_available():
    for dt, name in [(torch.float32, "FP32"), (torch.float64, "FP64")]:
        a = torch.randn(2926, 400, device="cuda", dtype=dt)
        b = torch.randn(400, 2926, device="cuda", dtype=dt)
        c = a @ b
        torch.cuda.synchronize()
        t0 = time.time()
        nrep = 50 if dt == torch.float32 else 10
        for _ in range(nrep):
            c = a @ b
        torch.cuda.synchronize()
        print(f"  RTX 5050 {name} 2926x400x2926 matmul: {(time.time()-t0)/nrep*1e3:.3f} ms", flush=True)

# Check FeMoCo spectrum lower bound for total rank m = R * C!
e = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/moonshot_dfthcsos/femoco_eigh.npz")
ev = e["evals_desc"]
pos = ev[ev > 0]
neg = ev[ev < 0]
print(f"\nFeMoCo G_target spectrum: {len(pos)} pos, {len(neg)} neg, neg_tail={math.sqrt(float(np.sum(neg**2)))*1e3:.4f} mHa")
for m in (350, 384, 392, 396, 400, 405, 406, 413, 416, 420, 432, 450):
    tail = math.sqrt(float(np.sum(pos[m:]**2) + np.sum(neg**2))) * 1e3
    print(f"  Rank m={m:3d} spectral lower bound on error_2: {tail:7.4f} mHa  (slack below 20 mHa: {20.0 - tail:7.4f} mHa)")

from dfthcsos.verify import heuristic_costs
print("\n=== EXACT SpinFreeData_V1 COST TABLE (N=76, brot=7, J=5) ===")
print(f"{'(R,B,C)':>14} {'RC':>4} {'A':>5} {'nsel':>4} {'T_out':>5} {'T_in':>5} {'T_giv':>5} {'T_heur':>6} {'Q_hp':>4} {'Q_ht':>4} {'Q_tot':>5} {'T_ang_est':>9} {'Score@46.86':>12} {'Score@48.0':>11}")
for R, B, C, brot, J in [
    (9, 127, 45, 7, 5),
    (9, 127, 44, 7, 5),
    (8, 127, 50, 7, 5),
    (8, 127, 49, 7, 5),
    (8, 127, 48, 7, 5),
    (8, 126, 50, 7, 5),
    (8, 118, 50, 7, 5),
    (8, 118, 51, 7, 5),
    (7, 127, 58, 7, 5),
    (7, 127, 59, 7, 5),
    (7, 127, 60, 7, 5),
    (7, 127, 57, 7, 5),
    (7, 127, 56, 7, 5),
    (6, 127, 67, 7, 5),
    (8, 127, 50, 8, 5),
    (9, 127, 45, 8, 5),
    (8, 127, 50, 7, 3),
    (8, 127, 50, 7, 6),
    (7, 127, 58, 7, 3),
]:
    h = heuristic_costs(76, R, B, C, brot)
    A = 76 + R * B
    nsel = (A - 1).bit_length()
    ang_p = J * brot
    ang_t_max = 128 - nsel - ang_p
    q_tot = h["persistent_qubits"] + ang_p + max(h["temporary_qubits"], ang_t_max)
    # Compare with exp-f229 full-XOR (3415*2=6830 at A=1219, brot=7, J=5) and public SOTA (~6090)
    # Wait: let's show T_ang_2p scaled linearly with A (conservative!)
    t_ang_2p = 6100.0 * (A / 1219.0) * ((brot - 1) / 6.0)
    t_tot = h["toffoli"] + t_ang_2p
    sc46 = 46.862 * t_tot * q_tot / 1e6
    sc48 = 48.0 * t_tot * q_tot / 1e6
    print(f"({R:2d},{B:3d},{C:2d})b{brot}J{J} {R*C:4d} {A:5d} {nsel:4d} {h['outer_state_prep_toffoli']:5d} {h['inner_state_prep_toffoli']:5d} {h['givens_rotations_toffoli']:5d} {h['toffoli']:6d} {h['persistent_qubits']:4d} {h['temporary_qubits']:4d} {q_tot:5d} {t_ang_2p:9.0f} {sc46:11.2f}M {sc48:10.2f}M")
