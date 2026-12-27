# SPDX-License-Identifier: Apache-2.0
"""Read-only exact projection of our 2-slice L=13 Free-F' + Free-R involution engine
onto ALL-GREEN tables:
  1. #46 All-Green J=6, brot=8 (A=1237, Q=436, T_heur=7243, lambda_eff=47.02467653245807)
  2. #48 All-Green J=5, brot=7 (A=1727, Q=405, T_heur=6517, lambda_eff=47.512415208)
"""
import json
import numpy as np
from test_full_2slice_involution import gf2_rank

GREEN_J6 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave11_753092_sub240m\cleanC\best\submission.npz"
GREEN_J5 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\work\best\submission.npz"

def audit_table(path, label, J, brot, Q_tot, T_heur, lam, baseline_ccx, baseline_score):
    npz = np.load(path)
    aw = npz["angle_words"].astype(np.int64)
    A, E = aw.shape
    K = (E + J - 1) // J
    pad = K * J - E
    if pad > 0:
        aw = np.concatenate([aw, np.zeros((A, pad), dtype=np.int64)], axis=1)

    H4 = A // 16
    H3 = A // 8
    rem4 = A - 16 * H4
    rem3 = A - 8 * H3
    print(f"\n=== {label}: A={A}, E={E}, J={J}, brot={brot}, K={K} | 4+7: {H4}x16+{rem4} | 3+8: {H3}x8+{rem3} ===")
    ranks47 = []
    ranks38 = []
    ker_dims = []
    for k in range(K):
        cur = aw[:, J * k : J * (k + 1)]
        prv = np.zeros_like(cur) if k == 0 else aw[:, J * (k - 1) : J * k]
        D = np.stack([((cur[:, j] ^ prv[:, j]) >> b) & 1 for j in range(J) for b in range(brot)], axis=1).astype(np.uint8)
        ker_dims.append(J * brot - gf2_rank(D))
        G4 = D[:16 * H4].reshape(H4, 16, J * brot)
        M4 = (G4 ^ G4[:, :1, :] ^ G4[:1, :, :] ^ G4[:1, :1, :])[1:, 1:, :]
        r4 = gf2_rank(M4.reshape((H4 - 1) * 15, J * brot))
        ranks47.append(r4)
        G3 = D[:8 * H3].reshape(H3, 8, J * brot)
        M3 = (G3 ^ G3[:, :1, :] ^ G3[:1, :, :] ^ G3[:1, :1, :])[1:, 1:, :]
        r3 = gf2_rank(M3.reshape((H3 - 1) * 7, J * brot))
        ranks38.append(r3)

    print(f"  ker(Delta_k^T) dims : {ker_dims}")
    print(f"  4+7 mixed ranks     : {ranks47} (sum={sum(ranks47)})")
    print(f"  3+8 mixed ranks     : {ranks38} (sum={sum(ranks38)})")

    # Compute exact qubit budget & feasibility of our 2-slice L=13 Free-F' + Free-R engine!
    sel_q = int(np.ceil(np.log2(A)))
    word_q = J * brot
    free_q = 128 - sel_q - word_q
    print(f"  Qubits: sel={sel_q}, words={word_q}, free_scratch={free_q} (cap=128)")
    # For static 4+7 L=13 with 2-slice Free-F' + Free-R:
    # Needs: low_ccx + (H4 - (sel_q - 4 + 1)) pure+mixed high + ~5 selectors <= free_q!
    low_ccx = 11 - min(5, ker_dims[1]) if J >= 5 else 11
    high_need = H4 - (sel_q - 4 + 1)  # 77 - 8 = 69 for A=1237; 107 - 8 = 99 for A=1727!
    static_need = low_ccx + high_need + 5
    print(f"  Static 4+7 L=13 scratch needed: {low_ccx} low + {high_need} high/mix + 5 sel = {static_need} vs free_scratch={free_q}")
    return {
        "label": label, "A": A, "E": E, "J": J, "brot": brot, "K": K,
        "H4": H4, "rem4": rem4, "H3": H3, "rem3": rem3,
        "sel_q": sel_q, "word_q": word_q, "free_scratch": free_q,
        "ker_dims": ker_dims, "ranks47": ranks47, "ranks38": ranks38,
        "static_47_scratch_needed": static_need,
        "static_47_fits_128q": static_need <= free_q,
        "baseline_ccx": baseline_ccx, "baseline_score": baseline_score,
        "Q_total": Q_tot, "T_heur": T_heur, "lambda_eff": lam,
    }

res = {}
res["allgreen_J6_b8"] = audit_table(GREEN_J6, "#46 All-Green J=6 b=8", 6, 8, 436, 7243, 47.02467653245807, 4097, 316501090.19)
res["allgreen_J5_b7"] = audit_table(GREEN_J5, "#48 All-Green J=5 b=7", 5, 7, 405, 6517, 47.512415208, 4859, 312402444.66)
with open("allgreen_projection.json", "w") as f:
    json.dump(res, f, indent=2)
print("\nSaved allgreen_projection.json!")
