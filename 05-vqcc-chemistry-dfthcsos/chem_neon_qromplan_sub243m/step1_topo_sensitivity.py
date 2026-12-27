"""Step 1: Verify legal sensitivity-sorted topological ordering of guarded.npz Givens tree."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
GUARDED = ASTRA / "guarded.npz"
REF = ASTRA / "reference.npz"

sys.path.insert(0, str(ASTRA))
import chem  # noqa: E402
from train import Objective, amplitude  # noqa: E402

torch.set_num_threads(2)

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
te = d["tree_edges"].astype(np.int64)
W0 = d["W"].astype(np.float64)
H2_I0 = d["H2_I"].astype(np.float64)
o0 = H2_I0 - W0.sum(axis=1)
ref = dict(np.load(REF))
G_np = ref["G"].astype(np.float64)
G_gpu = torch.as_tensor(G_np, device="cuda", dtype=torch.float32)

# Decode exact vectors of guarded.npz
u0 = chem.decode(aw * chem.step, te)
u2 = u0[76:].reshape(9, 127, 76)
t2 = (aw[76:] * chem.step).reshape(9, 127, 75)

# Exact per-edge diagonal Hessian sensitivity at guarded.npz:
# diag[r, b, e] = 2 * ||(W X)[r, b]||^2 * amp[r, b, e]^2
X = chem.factors(u2, W0)
strength = np.sum((W0 @ X.reshape(9, 45, -1)) ** 2, axis=-1, keepdims=True)  # (9, 127, 1)
amp = amplitude(t2, te)  # (9, 127, 75)
edge_sens_mat = 2.0 * strength * (amp ** 2) * (chem.step ** 2) * 1e6  # in mHa^2 per step^2
edge_sens = edge_sens_mat.sum(axis=(0, 1))  # (75,)

print("=== ORIGINAL tree_edges per-slot sensitivity (mHa^2 for 1-step RMS) ===")
orig_slot_sens = edge_sens.reshape(15, 5).sum(axis=1)
for k in range(15):
    print(f"  slot {k:2d}: sum={orig_slot_sens[k]:9.2f} | edges={np.round(edge_sens[5*k:5*k+5], 2).tolist()}")
print(f"  slots 0..5 share: {orig_slot_sens[:6].sum() / orig_slot_sens.sum() * 100:.2f}% | slots 6..14 share: {orig_slot_sens[6:].sum() / orig_slot_sens.sum() * 100:.2f}%")

# Build exact dependency DAG preserving Givens decode semantics:
# Edge e=(p, c) modifies v[p] and creates v[c].
# Two edges commute iff they share NO vertex!
# So for every vertex v, the relative order of ALL edges touching v MUST be preserved!
# Let's verify: if edge i precedes edge j and {p_i, c_i} & {p_j, c_j} != empty, then i -> j is a DAG edge!
preds = [set() for _ in range(75)]
succs = [set() for _ in range(75)]
last_touch = {}
for idx, (p, c) in enumerate(te):
    p, c = int(p), int(c)
    for v in (p, c):
        if v in last_touch:
            prev = last_touch[v]
            preds[idx].add(prev)
            succs[prev].add(idx)
        last_touch[v] = idx

# Compute subtree-aware priority (max sensitivity among self and descendants, or edge_sens directly)
# Greedy topological sort picking ready edge with highest edge_sens (tie-break by subtree sum)
sub_sens = edge_sens.copy()
for idx in reversed(range(75)):
    for nxt in succs[idx]:
        sub_sens[idx] = max(sub_sens[idx], sub_sens[nxt])

indeg = [len(preds[i]) for i in range(75)]
ready = [i for i in range(75) if indeg[i] == 0]
order = []
while ready:
    # Pick highest edge_sens (tie-break: highest sub_sens)
    best = max(ready, key=lambda i: (edge_sens[i], sub_sens[i]))
    ready.remove(best)
    order.append(best)
    for nxt in succs[best]:
        indeg[nxt] -= 1
        if indeg[nxt] == 0:
            ready.append(nxt)
assert len(order) == 75
order = np.array(order, dtype=np.int64)
te_sorted = te[order]
aw_sorted = aw[:, order]

# Verify EXACT bit-for-bit identical vector decoding!
u_check = chem.decode(aw_sorted * chem.step, te_sorted)
max_diff = float(np.max(np.abs(u_check - u0)))
print(f"\nExact topological reorder vector max_abs_diff = {max_diff:.3e} (MUST be < 1e-15!)")
assert max_diff < 1e-14

sorted_sens = edge_sens[order]
sorted_slot_sens = sorted_sens.reshape(15, 5).sum(axis=1)
print("\n=== SENSITIVITY-SORTED tree_edges per-slot sensitivity (mHa^2) ===")
for k in range(15):
    print(f"  slot {k:2d}: sum={sorted_slot_sens[k]:9.2f} | edges={np.round(sorted_sens[5*k:5*k+5], 2).tolist()}")
print(f"  slots 0..5 share: {sorted_slot_sens[:6].sum() / sorted_slot_sens.sum() * 100:.2f}% | slots 6..14 share: {sorted_slot_sens[6:].sum() / sorted_slot_sens.sum() * 100:.2f}%")
print(f"  slots 8..14 share: {sorted_slot_sens[8:].sum() / sorted_slot_sens.sum() * 100:.2f}% (35 lightest edges!)")

# Also test PURE SIGNED GAUGE conversion on te_sorted (bit6 == bit5 on ALL 75 columns!)
def exact_signed_gauge_words(aw_in, edges):
    v = chem.decode(aw_in * chem.step, edges)
    z = np.empty_like(aw_in)
    for k in reversed(range(75)):
        a, b = edges[k]
        x, y = v[:, a].copy(), v[:, b].copy()
        n = np.rint(np.arctan2(y, x) / chem.step).astype(np.int64)
        q = (n % 64) ^ (((n >> 5) & 1) << 6)
        z[:, k] = q
        v[:, a] = np.hypot(x, y) * np.where(((n - q) % 128) == 0, 1.0, -1.0)
    return z

aw_sg = exact_signed_gauge_words(aw_sorted, te_sorted)
u_sg = chem.decode(aw_sg * chem.step, te_sorted)
sg_diff = float(np.max(np.minimum(np.max(np.abs(u_sg - u0), axis=1), np.max(np.abs(u_sg + u0), axis=1))))
off_sg = int(np.count_nonzero((aw_sg >> 6) ^ ((aw_sg >> 5) & 1)))
print(f"\nPure signed-gauge on sorted tree: off_signed={off_sg} (MUST be 0), max vector diff up to sign={sg_diff:.3e}")
assert off_sg == 0 and sg_diff < 1e-13

# Save sorted exact starting point!
np.savez(
    WORK / "sorted_base.npz",
    H1_I=d["H1_I"],
    H2_I=d["H2_I"],
    Hsym_lower=d["Hsym_lower"],
    U=d["U"],
    W=d["W"],
    angle_words=aw_sg,
    tree_edges=te_sorted,
    orig_order=order,
    edge_sens=sorted_sens,
)
print(f"Saved {WORK / 'sorted_base.npz'}")
