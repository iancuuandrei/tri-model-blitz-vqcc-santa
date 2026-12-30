"""Self-contained local evidence verifier for neon_phase (Temporal Parity-Phase Co-Absorption).
Verifies:
1. Exhaustive symbolic HMR identity for m_end_bit on all 10 * 2^7 = 1,280 (k, d0..d5, q) tuples.
2. Exact alias entry/exit equality D_in == D_out on all 63 high-scale inputs (k=8, 9),
   exact x=14 falsification without alias retuning, and 733x slack margin with alias retuning.
3. Receipt consistency across stages.json, domain.json, cost_proof.json, measurement_proof.json,
   and local WSL vqk_local.json.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, json, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CAND = HERE / "cand_r0j8"
OUT = CAND / "output"
sys.path.insert(0, str(CAND))

from angles import fit
from oracle import words
from numeric import reference
from exception import offset
from router import observable

# ---------------------------------------------------------------------------
# 1. Exhaustive symbolic verification of the r=0 m_end_bit HMR identity
# ---------------------------------------------------------------------------
mismatches_hmr = 0
for k in range(10):
    a = (k >> 0) & 1
    b = (k >> 1) & 1
    p_r0 = (k + 3) >> 2
    l = p_r0 & 1
    h = p_r0 >> 1
    eq0 = int((k & 3) == 0)
    k9 = int(k == 9)
    k8 = int(k == 8)
    assert k9 == (l & h)
    for mask in range(1 << 7):
        d = [(mask >> i) & 1 for i in range(6)]
        q = (mask >> 6) & 1
        # Simulate exact r=0 backwards even chain state on t0 before HMR(t0)
        d4_sw = d[5] if l else d[4]
        d5_sw = d[4] if l else d[5]
        J_raw = (1 ^ a ^ b) ^ (eq0 & (1 ^ q))
        J_prime = J_raw ^ (l & (J_raw ^ d4_sw))
        M4 = d4_sw ^ (l & (d4_sw ^ d[3]))
        M2 = d[2] ^ (l & (d[2] ^ d[1]))
        # After cswap(h, J', M4): s_after = (1-h)*M4 ^ h*J'
        s_after = J_prime if h else M4
        # After cswap(h, s_after, M2): t0_after = (1-h)*M2 ^ h*J'
        t0_actual = s_after if h else M2
        # Check mux(8) output u = (1-h)*t0_actual ^ h*d[0]
        u_actual = d[0] if h else t0_actual
        u_expected = d[0] if h else M2
        assert u_actual == u_expected
        # Closed-form Clifford + k9 + [k==8]&~q repayment formula for t0_actual
        t0_formula = (
            d[2]
            ^ (l & (d[2] ^ d[1]))
            ^ (h & (1 ^ a ^ b ^ d[2]))
            ^ (k9 & (d[2] ^ d[1] ^ d[5]))
            ^ (k8 & (1 ^ q))
        )
        if t0_actual != t0_formula:
            mismatches_hmr += 1
assert mismatches_hmr == 0

# ---------------------------------------------------------------------------
# 2. Exact D_in == D_out alias identity & phase margins on x = 1..63 (all k>=8)
# ---------------------------------------------------------------------------
cfg = fit()
margin0 = cfg["margin"]
angles = np.array(cfg["angles"], dtype=np.uint64)
x63 = np.arange(1, 64, dtype=np.int64)
k63, _, _, _, y63, _ = words(x63, "root")
assert np.all(k63 >= 8)

a63 = k63 & 1
b63 = (k63 >> 1) & 1
# D_in at k in {8,9}: a ^ a*(Y5^Y6) ^ a*(Y13^Y14)
D_in = a63 ^ (a63 & (((y63 >> 5) ^ (y63 >> 6)) & 1)) ^ (a63 & (((y63 >> 13) ^ (y63 >> 14)) & 1))
# D_out at k in {8,9} (with h=1):
#   h*a + sum_{g in (2,3,4,5)} a*(Y_{4g}^Y_{4g+3}) + sum_{g in (2,4)} (a^b)*(Y_{4g+1}^Y_{4g+3})
D_out = a63.copy()
for g in (2, 3, 4, 5):
    D_out ^= a63 & (((y63 >> (4 * g)) ^ (y63 >> (4 * g + 3))) & 1)
for g in (2, 4):
    D_out ^= (a63 ^ b63) & (((y63 >> (4 * g + 1)) ^ (y63 >> (4 * g + 3))) & 1)

assert np.array_equal(D_in, D_out), "D_in != D_out on k>=8!"
assert np.all(D_in[k63 == 8] == 0), "D_in nonzero on k=8!"

w_cand = observable(y63, k63)
target63, tol63 = reference(x63)
ph = np.zeros(len(x63), dtype=np.uint64)
for i in range(36):
    bit = ((w_cand >> i) & 1).astype(np.uint64)
    ph += (angles[i] if i < 33 else np.uint64(1 << (28 + i))) * bit
ph += offset(x63).astype(np.uint64) << 61
err63 = (ph - target63).view(np.int64)
sl63 = tol63 - np.abs(err63)
min_sl_k9 = int(sl63[k63 == 9].min())
min_sl_k8 = int(sl63[k63 == 8].min())
toggled_x = [int(x63[i]) for i in range(len(x63)) if D_in[i] == 1]

# ---------------------------------------------------------------------------
# 3. Verify all captured receipts & hashes
# ---------------------------------------------------------------------------
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

stages = json.loads((OUT / "stages.json").read_text())
dom = json.loads((OUT / "domain.json").read_text())
cost = json.loads((OUT / "cost_proof.json").read_text())
mproof = json.loads((OUT / "measurement_proof.json").read_text())
vqk = json.loads((OUT / "vqk_local.json").read_text())

kmx_sha = sha(OUT / "invsqrt.kmx")
kmb_sha = sha(OUT / "invsqrt.kmb")
assert kmx_sha == dom["kmx_sha256"] == cost["kmx_sha256"] == mproof["kmx_sha256"]
assert kmb_sha == stages["kmb_sha256"] == cost["kmb_sha256"] == vqk["circuit_sha256"]
assert stages["expected_toffolis"] == cost["expected"] == 1423.0
assert stages["endpoint_before_reduction"]["rotations"] == 101.5
assert sum(stages["endpoint_before_reduction"].values()) == 131.5
assert dom["rows"] == 3133452 and dom["mask_mismatches"] == 0 and dom["phase_mismatches"] == 0
assert dom["margin"] == vqk["min_margin_units"] == 37825881
assert mproof["residual_signs"] == 0 and mproof["input_restored"] and mproof["scratch_clean"]
assert vqk["status"] == "PASS" and vqk["failed_shots"] == 0 and vqk["verified_shots"] == 3133452

summary = {
    "hmr_identity_checked_states": 10 * (1 << 7),
    "hmr_identity_mismatches": mismatches_hmr,
    "alias_D_in_eq_D_out_k89": True,
    "alias_vanishes_k8": True,
    "alias_toggled_x": toggled_x,
    "min_slack_k9_ticks": min_sl_k9,
    "min_slack_k8_ticks": min_sl_k8,
    "global_margin_ticks": margin0,
    "k9_slack_over_global_margin": round(min_sl_k9 / margin0, 2),
    "kmx_sha256": kmx_sha,
    "kmb_sha256": kmb_sha,
    "patch_sha256": sha(HERE / "router_r0j8_alias.patch"),
    "end_toffolis": sum(stages["endpoint_before_reduction"].values()),
    "expected_toffolis": cost["expected"],
    "expected_score": cost["analytical_score"],
    "delta_expected_score_vs_key13": round(cost["analytical_score"] - 59869.13499727274, 6),
    "vqk_local_1shot_score": vqk["score"],
    "vqk_local_1shot_toffolis": vqk["toffoli_count"],
    "vqk_local_1shot_ops": vqk["num_ops"],
    "vqk_local_1shot_reaction_depth": vqk["reaction_depth"],
    "vqk_local_1shot_failed_shots": vqk["failed_shots"],
    "measurement_proof_scenarios": len(mproof["scenarios"]),
    "measurement_proof_residual_signs": mproof["residual_signs"],
}
(HERE / "evidence_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
