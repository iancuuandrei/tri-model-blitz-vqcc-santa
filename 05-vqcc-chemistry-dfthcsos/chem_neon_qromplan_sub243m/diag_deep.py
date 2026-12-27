import json
import sys
import time
from pathlib import Path
import numpy as np

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50\guarded.npz")
REF = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50\reference.npz")
sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")))
import chem  # noqa: E402

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
te = d["tree_edges"].astype(np.int64)
W = d["W"].astype(np.float64)
H2_I = d["H2_I"].astype(np.float64)
o = H2_I - W.sum(axis=1)
A = len(aw)  # 1219

# Helper: mixed part on first 1216 rows (76 complete 16-row banks):
# x[h, l] ^ x[h, 0] ^ x[0, l] ^ x[0, 0] for h=1..75, l=1..15 -> 75*15 = 1125 bits
def mixed_mat(arr_a_by_m):
    """arr_a_by_m: (1219, m) binary -> (75*15, m) binary mixed matrix on full 76 banks."""
    x = arr_a_by_m[:1216].reshape(76, 16, -1)
    m = x ^ x[:, :1, :] ^ x[:1, :, :] ^ x[:1, :1, :]
    return m[1:, 1:, :].reshape(-1, arr_a_by_m.shape[1])

def gf2_rank_and_nullspace(M):
    """M: (rows, cols) uint8 -> (rank, basis of right nullspace shape (nullity, cols))."""
    M = M.copy().astype(np.uint8)
    nrows, ncols = M.shape
    pivots = []
    r = 0
    for c in range(ncols):
        # find pivot
        nz = np.flatnonzero(M[r:, c])
        if len(nz) == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        # eliminate all other rows
        others = np.flatnonzero(M[:, c])
        others = others[others != r]
        if len(others):
            M[others] ^= M[r]
        pivots.append(c)
        r += 1
        if r == nrows:
            break
    piv_set = set(pivots)
    free = [c for c in range(ncols) if c not in piv_set]
    ns = []
    for fc in free:
        v = np.zeros(ncols, dtype=np.uint8)
        v[fc] = 1
        for ri, pc in enumerate(pivots):
            if M[ri, fc]:
                v[pc] = 1
        ns.append(v)
    return len(pivots), np.array(ns, dtype=np.uint8) if ns else np.zeros((0, ncols), dtype=np.uint8)

print("=== 1. EXACT MIXED OUTPUT RELATIONS IN GUARDED.NPZ (DELTA vs RAW BATCHES) ===")
# Check pi-gauge pattern p(a % 16)
off0 = ((aw[:, 0] >> 6) ^ ((aw[:, 0] >> 5) & 1)).astype(np.uint8)
pat = off0[:16]
all_same_pat = True
for c in range(75):
    offc = ((aw[:, c] >> 6) ^ ((aw[:, c] >> 5) & 1)).astype(np.uint8)
    if not np.array_equal(offc, pat[np.arange(A) % 16]):
        all_same_pat = False
        break
print(f"All 75 cols share identical low-4-bit pi-gauge pattern? {all_same_pat} | pat[0..15]={pat.tolist()}")

total_delta_rank = 0
total_raw_rank = 0
for k in range(15):
    raw_blk = aw[:, 5*k:5*k+5]
    dl_blk = raw_blk if k == 0 else (raw_blk ^ aw[:, 5*(k-1):5*(k-1)+5])
    # Extract 30 active bits (bits 0..5 of each of 5 words; bit 6 = bit 5 ^ pat(l) so mixed(bit6) == mixed(bit5)!)
    dl_bits = np.stack([(dl_blk[:, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
    raw_bits = np.stack([(raw_blk[:, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
    rk_dl, ns_dl = gf2_rank_and_nullspace(mixed_mat(dl_bits))
    rk_raw, ns_raw = gf2_rank_and_nullspace(mixed_mat(raw_bits))
    total_delta_rank += rk_dl
    total_raw_rank += rk_raw
    # Describe each nullspace relation on delta
    rel_desc = []
    for v in ns_dl:
        terms = [f"w{idx//6}b{idx%6}" for idx in np.flatnonzero(v)]
        rel_desc.append("^".join(terms))
    raw_desc = []
    for v in ns_raw:
        terms = [f"w{idx//6}b{idx%6}" for idx in np.flatnonzero(v)]
        raw_desc.append("^".join(terms))
    print(f"slot {k:2d}: delta_rank={rk_dl:2d} ({len(ns_dl)} rels: {rel_desc}) | raw_rank={rk_raw:2d} ({len(ns_raw)} rels: {raw_desc})")
print(f"TOTAL delta_rank={total_delta_rank} / 450 ({450-total_delta_rank} rels) | raw_rank={total_raw_rank} / 450")

# Check per-bit ranks across ALL 75 columns for delta!
print("\n=== 2. PER-BIT (0..5) RANK OF DELTA[k] ===")
for k in range(15):
    raw_blk = aw[:, 5*k:5*k+5]
    dl_blk = raw_blk if k == 0 else (raw_blk ^ aw[:, 5*(k-1):5*(k-1)+5])
    br = []
    for b in range(6):
        bm = np.stack([(dl_blk[:, j] >> b) & 1 for j in range(5)], axis=1).astype(np.uint8)
        r_b, _ = gf2_rank_and_nullspace(mixed_mat(bm))
        br.append(r_b)
    print(f"  slot {k:2d}: bit0..5 ranks = {br} (sum={sum(br)})")

# Check fixed-word lower bound on error_2 for guarded.npz!
print("\n=== 3. FIXED-WORD LOWER BOUND & EXACT METRICS ON GUARDED.NPZ ===")
refdata = dict(np.load(REF))
G = refdata["G"]  # (2926, 2926)
u_all = chem.decode(aw * chem.step, te)
u2 = u_all[76:].reshape(9, 127, 76)
P_all = chem.pack(u2).reshape(9 * 127, -1)  # (1143, 2926)
# Orthonormal basis of row space of P_all -> rank <= 1143
Q_basis, _ = np.linalg.qr(P_all.T, mode="reduced")  # (2926, 1143)
GQ = G @ Q_basis
proj_norm_sq = np.sum((Q_basis.T @ GQ) ** 2)
G_norm_sq = np.sum(G ** 2)
lb_unrestricted = np.sqrt(max(0.0, G_norm_sq - proj_norm_sq))
print(f"Unrestricted fixed-word error_2 lower bound (all 1143 vectors): {lb_unrestricted*1e3:.4f} mHa")

# Per-rank block fixed-word check: how close is current X^T X to G?
X = chem.factors(u2, W)
e2_now = np.linalg.norm(X.T @ X - G)
print(f"Current guarded.npz error_2: {e2_now*1e3:.6f} mHa")
# Also check exact unconstrained best W on fixed u2 (quick 20-step check on GPU!)
import torch
print("PyTorch CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
