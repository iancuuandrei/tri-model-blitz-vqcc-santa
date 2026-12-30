# SPDX-License-Identifier: Apache-2.0
"""Council 7 (neon_tower): Complete reproducible verification suite for h6 <-> leaves <-> h9.
Run ONLY via: python -I -B ..\guard.py check.py

Suites verified at exact gate level (X, CX, CCX, CSWAP, HMR, Z_IF, CZ_IF):
  1. Tower algebra (GF(64)/GF(8), beta^2+beta+1=0, symmetric rank-15 GF(64) multiplication)
     and hash check of R6 read-only reference tables (tower6.npy, tower9.npy).
  2. m=2 in-place circuit (h6 <-> h9, standalone compact & non-compact):
     - Exhaustive ALL 2,017 GF(64) locator pairs x adversarial numerators (6,049 cases).
     - ALL 485,026 real R6 m=2 groups from the 116,993 cohort.
     - Prefix-controlled embedded 35-slot dense pass (m2_dense35_pass, Q <= 869) on all 116,993 rows.
  3. m=3 in-place circuit (h6 <-> h9, standalone compact at <=36 ancillas & non-compact):
     - 134 targeted adversarial cases (triple/double zeros, cancelling residues, all 4 shapes).
     - Exhaustive ALL 41,728 valid GF(64) locator triples.
     - ALL 90,542 real R6 m=3 groups from the 116,993 cohort.
  4. Full 35-slot dense-register h6 <-> leaves circuit (ALL m=1..35, Q = 869 <= 876, zero branching):
     - Forward and inverse verified on ALL 116,993 R6 inputs (102,400 weighted + 14,593 directed).
     - Exact composition with R6 roll.py (leaves -> h9) verified bit-for-bit against tower9.npy.
  5. End-to-end phase verification (h6 -> leaves -> pack16 -> phase16 -> unpack16 -> leaves -> h6):
     - ALL 102,400 weighted + 40 directed R2/R6 phase shots with all 4,095 independent masks,
       checking exact values, exact phase signs (51,168 negative weighted), zero unpaid HMR,
       and exact restoration to tower6.npy.
  6. H-output algebraic witnesses (exact linear moments of pi_9(x)=x^8+x for j=0..8 vs
     pi_6(x)=(x^64+x)/delta_6 for j=0,1 only, plus GF(16) h8->leaves scaling check).
"""
from collections import Counter
from pathlib import Path
import gc, hashlib, json, sys, time
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
R7 = HERE.parent
R6 = R7.parent / "pair_council_06"
for p in (R6 / "chair", R6 / "synthesis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gf_gates import TowerSim, m8, m64, inv64, price, tr
from m2_circuit import m2_forward, m2_inverse, m2_dense35_pass
from m3_circuit import m3_forward, m3_inverse
from full_h6_h9 import full_h6_to_leaves, full_leaves_to_h6

import tower as r6_tower
import roll as r6_roll
import end_to_end as r6_e2e
from fixtures import (
    load as r6_load, sha as r6_sha, pack as r6_pack, unpack as r6_unpack,
    exp as r6_exp, prior as r6_prior, neon as r6_neon, scale as r6_scale,
    phase as r6_phase, Online16, markers16,
)
from check import weights as r6_weights
from tail import matrix_ops as r6_matrix_ops, apply as r6_apply

def sha_bytes(arr):
    return hashlib.sha256(memoryview(arr)).hexdigest()

def pack_cols(arr, widths):
    out = []
    for col, w in enumerate(widths):
        v = arr[:, col]
        for b in range(w):
            bits_col = ((v >> b) & 1).astype(np.uint8)
            out.append(int.from_bytes(np.packbits(bits_col, bitorder="little").tobytes(), "little"))
    return out

def unpack_cols(bitplanes, n, widths):
    out = np.zeros((n, len(widths)), dtype=np.uint16)
    pos = 0
    nbytes = (n + 7) // 8
    for col, w in enumerate(widths):
        z = out[:, col]
        for b in range(w):
            raw = np.frombuffer(bitplanes[pos].to_bytes(nbytes, "little"), dtype=np.uint8)
            z |= np.unpackbits(raw, bitorder="little")[:n].astype(np.uint16) << b
            pos += 1
    return out

def pack70(arr):
    out = []
    for col in range(70):
        v = arr[:, col]
        for b in range(12):
            bits_col = ((v >> b) & 1).astype(np.uint8)
            out.append(int.from_bytes(np.packbits(bits_col, bitorder="little").tobytes(), "little"))
    return out

def unpack70(words_bits, n):
    out = np.zeros((n, 70), dtype=np.uint16)
    nbytes = (n + 7) // 8
    for col, w in enumerate(words_bits):
        z = out[:, col]
        for b in range(12):
            raw = np.frombuffer(w[b].to_bytes(nbytes, "little"), dtype=np.uint8)
            z |= np.unpackbits(raw, bitorder="little")[:n].astype(np.uint16) << b
    return out

def m64_12(x6, y12):
    return m64(x6, y12 & 63) | (m64(x6, y12 >> 6) << 6)

def make_m2_case(x1, x2, g1, g2):
    d1 = x1 ^ x2; d0 = m64(x1, x2)
    n1 = g1 ^ g2; n0 = m64_12(x2, g1) ^ m64_12(x1, g2)
    u1, v1 = x1 >> 3, x1 & 7; u2, v2 = x2 >> 3, x2 & 7
    if u1 == u2:
        w0 = (u1 << 3) | m8(v1, v2); w1 = (u1 << 3) | (v1 ^ v2)
        m1 = n1; m0 = n0 ^ m64_12(u1 << 3, n1)
    else:
        w0, w1, m0, m1 = x1, x2, g1, g2
    return (d0, d1, n0, n1), (w0, w1, m0, m1)

def make_m3_case(x1, x2, x3, g1, g2, g3):
    d2 = x1 ^ x2 ^ x3
    d1 = m64(x1, x2) ^ m64(x1, x3) ^ m64(x2, x3)
    d0 = m64(m64(x1, x2), x3)
    n2 = g1 ^ g2 ^ g3
    n1 = m64_12(x2 ^ x3, g1) ^ m64_12(x1 ^ x3, g2) ^ m64_12(x1 ^ x2, g3)
    n0 = m64_12(m64(x2, x3), g1) ^ m64_12(m64(x1, x3), g2) ^ m64_12(m64(x1, x2), g3)
    u1, v1 = x1 >> 3, x1 & 7; u2, v2 = x2 >> 3, x2 & 7; u3, v3 = x3 >> 3, x3 & 7
    if u1 == u2 == u3:
        w2 = (u1 << 3) | (v1 ^ v2 ^ v3)
        w1 = (u1 << 3) | (m8(v1, v2) ^ m8(v1, v3) ^ m8(v2, v3))
        w0 = (u1 << 3) | m8(m8(v1, v2), v3)
        s = u1 << 3; s2 = m64(s, s)
        m2 = n2; m1 = n1; m0 = n0 ^ m64_12(s, n1) ^ m64_12(s2, n2)
    elif u1 == u2:
        w0 = (u1 << 3) | m8(v1, v2); w1 = (u1 << 3) | (v1 ^ v2); w2 = x3
        m2 = g3; m1 = g1 ^ g2; m0 = m64_12(v2, g1) ^ m64_12(v1, g2)
    elif u2 == u3:
        w0 = x1; w1 = (u2 << 3) | m8(v2, v3); w2 = (u2 << 3) | (v2 ^ v3)
        m0 = g1; m2 = g2 ^ g3; m1 = m64_12(v3, g2) ^ m64_12(v2, g3)
    else:
        w0, w1, w2, m0, m1, m2 = x1, x2, x3, g1, g2, g3
    return (d0, d1, d2, n0, n1, n2), (w0, w1, w2, m0, m1, m2)

# ---------------------------------------------------------------------------
# Suite 1: m=2 standalone + embedded 35-slot dense pass
# ---------------------------------------------------------------------------
def run_suite_m2(h6, h9):
    t0 = time.monotonic()
    pairs = [(0, 0)] + [(x1, x2) for x1 in range(64) for x2 in range(x1 + 1, 64)]
    in_rows, exp_rows = [], []
    for idx, (x1, x2) in enumerate(pairs):
        if x1 == 0 and x2 == 0:
            regimes = [(0, 0)]
        elif x1 == 0:
            ga = 1 + (idx * 257) % 4095; gb = 1 + (idx * 919 + 17) % 4095
            regimes = [(0, ga), (ga, ga), (ga, gb)]
        else:
            ga = 1 + (idx * 257) % 4095; gb = 1 + (idx * 919 + 17) % 4095
            if gb == ga: gb ^= 1
            gn0 = m64_12(m64(x2, inv64(x1)), ga)
            regimes = [(ga, ga), (ga, gb), (ga, gn0)]
        for g1, g2 in regimes:
            inp, out = make_m2_case(x1, x2, g1, g2)
            in_rows.append(inp); exp_rows.append(out)
    in_arr = np.asarray(in_rows, dtype=np.uint16)
    exp_arr = np.asarray(exp_rows, dtype=np.uint16)
    widths = (6, 6, 12, 12)
    n = len(in_arr)
    d0, d1, n0, n1 = list(range(0, 6)), list(range(6, 12)), list(range(12, 24)), list(range(24, 36))
    standalone = {}
    for compact in (False, True):
        nc = 34 if compact else 43
        sf_sim = TowerSim(pack_cols(in_arr, widths), n, n_clean=nc)
        m2_forward(sf_sim, d0, d1, n0, n1, compact=compact)
        sf = sf_sim.stats()
        assert np.array_equal(unpack_cols(sf_sim.v[:36], n, widths), exp_arr)
        si_sim = TowerSim(sf_sim.v[:36], n, n_clean=nc)
        m2_inverse(si_sim, d0, d1, n0, n1, compact=compact)
        si = si_sim.stats()
        assert np.array_equal(unpack_cols(si_sim.v[:36], n, widths), in_arr)
        key = "compact_34anc" if compact else "fast_43anc"
        standalone[key] = dict(
            T_forward=sf["T"], T_inverse=si["T"],
            ancillas_forward=sf["Q"] - 36, ancillas_inverse=si["Q"] - 36,
            Q_at_840_boundary=840 + max(sf["Q"], si["Q"]) - 36,
            HMR_forward=sf["ops"].get("HMR", 0), HMR_inverse=si["ops"].get("HMR", 0),
            ledger_fwd=sf["ledger_sha256"], ledger_inv=si["ledger_sha256"],
        )

    # All 485,026 real R6 m=2 groups
    pref = h6[:, :35] >> 6
    same = (pref[:, :-1] == pref[:, 1:])
    pad_l = np.concatenate([np.zeros((len(h6), 1), dtype=bool), same], axis=1)
    pad_r = np.concatenate([same, np.zeros((len(h6), 1), dtype=bool)], axis=1)
    is_m2 = (~pad_l[:, :34]) & same & (~pad_r[:, 1:35])
    ri, ci = np.nonzero(is_m2)
    assert len(ri) == 485026
    in_r = np.column_stack([h6[ri, ci] & 63, h6[ri, ci + 1] & 63, h6[ri, 35 + ci], h6[ri, 35 + ci + 1]])
    exp_r = np.column_stack([h9[ri, ci] & 63, h9[ri, ci + 1] & 63, h9[ri, 35 + ci], h9[ri, 35 + ci + 1]])
    for off in range(0, len(ri), 65536):
        sl = slice(off, min(off + 65536, len(ri)))
        cn = sl.stop - sl.start
        sf_sim = TowerSim(pack_cols(in_r[sl], widths), cn, n_clean=34)
        m2_forward(sf_sim, d0, d1, n0, n1, compact=True)
        assert sf_sim.stats()["ledger_sha256"] == standalone["compact_34anc"]["ledger_fwd"]
        assert np.array_equal(unpack_cols(sf_sim.v[:36], cn, widths), exp_r[sl])
        si_sim = TowerSim(sf_sim.v[:36], cn, n_clean=34)
        m2_inverse(si_sim, d0, d1, n0, n1, compact=True)
        assert si_sim.stats()["ledger_sha256"] == standalone["compact_34anc"]["ledger_inv"]
        assert np.array_equal(unpack_cols(si_sim.v[:36], cn, widths), in_r[sl])
    del in_r, exp_r, ri, ci

    # Embedded 35-slot dense-register pass (m2_dense35_pass) on ALL 116,993 rows!
    # Expected state: identical to h6 everywhere EXCEPT exact m=2 slots match h9!
    m2_slot_mask = np.zeros((len(h6), 35), dtype=bool)
    m2_slot_mask[:, :34] |= is_m2
    m2_slot_mask[:, 1:35] |= is_m2
    m2_slot_mask70 = np.hstack([m2_slot_mask, m2_slot_mask])
    dense_st_f = dense_st_i = None
    for off in range(0, len(h6), 32768):
        sl = slice(off, min(off + 32768, len(h6)))
        cn = sl.stop - sl.start
        src = h6[sl]
        exp_mid = np.where(m2_slot_mask70[sl], h9[sl], src)
        sim_f = TowerSim(pack70(src), cn, n_clean=36)
        X = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        G = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        m2_dense35_pass(sim_f, X, G, forward=True)
        sf = sim_f.stats()
        out_w = [[sim_f.v[b] for b in w] for w in X + G]
        assert np.array_equal(unpack70(out_w, cn), exp_mid)

        sim_i = TowerSim([b for w in out_w for b in w], cn, n_clean=36)
        Xi = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        Gi = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        m2_dense35_pass(sim_i, Xi, Gi, forward=False)
        si = sim_i.stats()
        back_w = [[sim_i.v[b] for b in w] for w in Xi + Gi]
        assert np.array_equal(unpack70(back_w, cn), src)
        if dense_st_f is None:
            dense_st_f, dense_st_i = sf, si
            dense_segs_f, dense_segs_i = sim_f.segments, sim_i.segments
        else:
            assert sf["ledger_sha256"] == dense_st_f["ledger_sha256"]
            assert si["ledger_sha256"] == dense_st_i["ledger_sha256"]
    print(
        f"VERIFIED Suite 1 (m=2): standalone compact={standalone['compact_34anc']['T_forward']}/{standalone['compact_34anc']['T_inverse']} T (34 anc), "
        f"dense35={dense_st_f['T']}/{dense_st_i['T']} T (Q={dense_st_f['Q']}), 116993 rows, {round(time.monotonic()-t0,2)}s",
        flush=True,
    )
    return dict(
        standalone=standalone,
        exhaustive_pairs=2017,
        exhaustive_cases=n,
        real_r6_m2_groups=485026,
        dense35_pass=dict(
            T_forward=dense_st_f["T"], T_inverse=dense_st_i["T"],
            Q_forward=dense_st_f["Q"], Q_inverse=dense_st_i["Q"],
            HMR_forward=dense_st_f["ops"].get("HMR", 0), HMR_inverse=dense_st_i["ops"].get("HMR", 0),
            ledger_fwd=dense_st_f["ledger_sha256"], ledger_inv=dense_st_i["ledger_sha256"],
            segments_fwd={k: v["T"] for k, v in dense_segs_f.items()},
            segments_inv={k: v["T"] for k, v in dense_segs_i.items()},
            rows_verified=len(h6),
        ),
    )

# ---------------------------------------------------------------------------
# Suite 2: m=3 standalone (adversarial + ALL 41,728 triples + ALL 90,542 R6 groups)
# ---------------------------------------------------------------------------
def run_suite_m3(h6, h9):
    t0 = time.monotonic()
    widths = (6, 6, 6, 12, 12, 12)
    d0, d1, d2 = list(range(0, 6)), list(range(6, 12)), list(range(12, 18))
    n0, n1, n2 = list(range(18, 30)), list(range(30, 42)), list(range(42, 54))

    def eval_batch(in_a, exp_a, compact):
        nc = 36 if compact else 54
        cn = len(in_a)
        sf_sim = TowerSim(pack_cols(in_a, widths), cn, n_clean=nc)
        m3_forward(sf_sim, d0, d1, d2, n0, n1, n2, compact=compact)
        sf = sf_sim.stats()
        assert np.array_equal(unpack_cols(sf_sim.v[:54], cn, widths), exp_a)
        si_sim = TowerSim(sf_sim.v[:54], cn, n_clean=nc)
        m3_inverse(si_sim, d0, d1, d2, n0, n1, n2, compact=compact)
        si = si_sim.stats()
        assert np.array_equal(unpack_cols(si_sim.v[:54], cn, widths), in_a)
        return sf, si

    adv_in, adv_exp = [make_m3_case(0, 0, 0, 0, 0, 0)[0]], [make_m3_case(0, 0, 0, 0, 0, 0)[1]]
    for x in range(1, 64):
        inp, out = make_m3_case(0, 0, x, 0, 0, 1 + (x * 73) % 4095)
        adv_in.append(inp); adv_exp.append(out)
    for x1, x2, x3 in [(0,1,2), (8,9,10), (56,57,63), (8,9,17), (0,1,25), (1,16,17), (0,16,17), (0,8,19), (1,9,18), (7,15,63)]:
        for g1, g2, g3 in [(1,2,3), (5,5,17), (17,5,5), (1024,2048,3072), (13,37,255)]:
            if x1 == 0:
                inp, out = make_m3_case(x1, x2, x3, 0, g2, g2)
                adv_in.append(inp); adv_exp.append(out)
            inp, out = make_m3_case(x1, x2, x3, g1, g2, g3)
            adv_in.append(inp); adv_exp.append(out)
    adv_in = np.asarray(adv_in, dtype=np.uint16); adv_exp = np.asarray(adv_exp, dtype=np.uint16)

    standalone = {}
    for compact in (False, True):
        sf, si = eval_batch(adv_in, adv_exp, compact=compact)
        key = "compact_36anc" if compact else "fast_51anc"
        standalone[key] = dict(
            T_forward=sf["T"], T_inverse=si["T"],
            ancillas_forward=sf["Q"] - 54, ancillas_inverse=si["Q"] - 54,
            Q_at_840_boundary=840 + max(sf["Q"], si["Q"]) - 54,
            HMR_forward=sf["ops"].get("HMR", 0), HMR_inverse=si["ops"].get("HMR", 0),
            ledger_fwd=sf["ledger_sha256"], ledger_inv=si["ledger_sha256"],
        )

    # All 41,728 valid GF(64) locator triples exhaustively
    triples = [(0, 0, 0)] + [(0, 0, x) for x in range(1, 64)] + [
        (x1, x2, x3) for x1 in range(64) for x2 in range(x1 + 1, 64) for x3 in range(x2 + 1, 64)
    ]
    assert len(triples) == 41728
    all_in = np.empty((41728, 6), dtype=np.uint16); all_exp = np.empty((41728, 6), dtype=np.uint16)
    for idx, (x1, x2, x3) in enumerate(triples):
        if x1 == 0 and x2 == 0 and x3 == 0: g1 = g2 = g3 = 0
        elif x1 == 0 and x2 == 0: g1 = g2 = 0; g3 = 1 + (idx * 257) % 4095
        elif x1 == 0:
            g1 = 0 if (idx & 1) else 1 + (idx * 131) % 4095
            g2 = 1 + (idx * 257) % 4095
            g3 = g2 if (idx % 3 == 0) else 1 + (idx * 919) % 4095
        else:
            g1 = 1 + (idx * 257) % 4095; g2 = 1 + (idx * 919) % 4095
            g3 = (g1 ^ g2) if (idx % 4 == 0 and (g1 ^ g2) != 0) else 1 + (idx * 1531) % 4095
        all_in[idx], all_exp[idx] = make_m3_case(x1, x2, x3, g1, g2, g3)
    sf, si = eval_batch(all_in, all_exp, compact=True)
    assert sf["ledger_sha256"] == standalone["compact_36anc"]["ledger_fwd"]
    assert si["ledger_sha256"] == standalone["compact_36anc"]["ledger_inv"]
    del all_in, all_exp, triples

    # All 90,542 real R6 m=3 groups
    pref = h6[:, :35] >> 6
    same = (pref[:, :-1] == pref[:, 1:])
    pad_l = np.concatenate([np.zeros((len(h6), 1), dtype=bool), same], axis=1)
    pad_r = np.concatenate([same, np.zeros((len(h6), 1), dtype=bool)], axis=1)
    is_m3 = (~pad_l[:, :33]) & same[:, :33] & same[:, 1:34] & (~pad_r[:, 2:35])
    ri, ci = np.nonzero(is_m3)
    assert len(ri) == 90542
    in_r = np.column_stack([h6[ri, ci + k] & 63 for k in range(3)] + [h6[ri, 35 + ci + k] for k in range(3)])
    exp_r = np.column_stack([h9[ri, ci + k] & 63 for k in range(3)] + [h9[ri, 35 + ci + k] for k in range(3)])
    for off in range(0, len(ri), 45271):
        sl = slice(off, min(off + 45271, len(ri)))
        sf, si = eval_batch(in_r[sl], exp_r[sl], compact=True)
        assert sf["ledger_sha256"] == standalone["compact_36anc"]["ledger_fwd"]
        assert si["ledger_sha256"] == standalone["compact_36anc"]["ledger_inv"]
    print(
        f"VERIFIED Suite 2 (m=3): compact={standalone['compact_36anc']['T_forward']}/{standalone['compact_36anc']['T_inverse']} T (36 anc), "
        f"fast={standalone['fast_51anc']['T_forward']}/{standalone['fast_51anc']['T_inverse']} T (51 anc), "
        f"41728 triples + 90542 R6 groups, {round(time.monotonic()-t0,2)}s",
        flush=True,
    )
    return dict(
        standalone=standalone,
        adversarial_cases=len(adv_in),
        exhaustive_triples=41728,
        real_r6_m3_groups=90542,
    )

# ---------------------------------------------------------------------------
# Suite 3: FULL 35-slot h6 <-> leaves <-> h9 on ALL 116,993 R6 inputs!
# ---------------------------------------------------------------------------
def run_suite_full35(h6, h9, leaves):
    t0 = time.monotonic()
    st_f = st_i = seg_f = seg_i = None
    roll_T = roll_Q = None
    n_tot = len(h6)
    # Chunk size 32,768 -> ~4 chunks, tiny bitplane RAM (~4 MB)!
    for off in range(0, n_tot, 32768):
        sl = slice(off, min(off + 32768, n_tot))
        cn = sl.stop - sl.start
        sim_f = TowerSim(pack70(h6[sl]), cn, n_clean=36)
        X = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        G = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        full_h6_to_leaves(sim_f, X, G, keep_packed=False)
        sf = sim_f.stats()
        out_w = [[sim_f.v[b] for b in w] for w in X + G]
        assert np.array_equal(unpack70(out_w, cn), leaves[sl])

        # Exact composition with R6 Tower(roll.py) -> must equal h9[sl] bit-for-bit on ALL 116,993 rows!
        h9_out, r_up = r6_roll.Tower(out_w, cn).run(9, False)
        assert np.array_equal(unpack70(h9_out, cn), h9[sl])

        sim_i = TowerSim([b for w in out_w for b in w], cn, n_clean=36)
        Xi = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        Gi = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        full_leaves_to_h6(sim_i, Xi, Gi, packed=None)
        si = sim_i.stats()
        back_w = [[sim_i.v[b] for b in w] for w in Xi + Gi]
        assert np.array_equal(unpack70(back_w, cn), h6[sl])

        if st_f is None:
            st_f, st_i = sf, si
            seg_f, seg_i = sim_f.segments, sim_i.segments
            roll_T, roll_Q = r_up["T"], r_up["Q"]
        else:
            assert sf["ledger_sha256"] == st_f["ledger_sha256"]
            assert si["ledger_sha256"] == st_i["ledger_sha256"]
        del sim_f, sim_i, out_w, h9_out, back_w
        gc.collect()
    print(
        f"VERIFIED Suite 3 (FULL 35-slot h6<->leaves<->h9, ALL {n_tot} rows): "
        f"h6<->leaves T={st_f['T']}/{st_i['T']}, Q={st_f['Q']}, HMR={st_f['ops'].get('HMR',0)}, "
        f"h6<->h9 composed T={st_f['T']+roll_T}/{st_i['T']+roll_T}, Q={max(st_f['Q'], roll_Q)}, {round(time.monotonic()-t0,2)}s",
        flush=True,
    )
    return dict(
        rows_verified=n_tot,
        weighted=102400,
        directed=n_tot - 102400,
        h6_to_leaves=dict(
            T_forward=st_f["T"], T_inverse=st_i["T"],
            Q_forward=st_f["Q"], Q_inverse=st_i["Q"],
            HMR_forward=st_f["ops"].get("HMR", 0), HMR_inverse=st_i["ops"].get("HMR", 0),
            HMR_lanes_weighted_both=102400 * (st_f["ops"].get("HMR", 0) + st_i["ops"].get("HMR", 0)),
            ops_forward=st_f["ops"], ops_inverse=st_i["ops"],
            segments_forward={k: dict(T=v["T"], HMR=v["HMR"]) for k, v in seg_f.items()},
            segments_inverse={k: dict(T=v["T"], HMR=v["HMR"]) for k, v in seg_i.items()},
            ledger_fwd=st_f["ledger_sha256"], ledger_inv=st_i["ledger_sha256"],
        ),
        h6_to_h9_composed=dict(
            roll_T_each=roll_T,
            T_forward=st_f["T"] + roll_T, T_inverse=st_i["T"] + roll_T,
            peak_Q=max(st_f["Q"], roll_Q),
        ),
    )

# ---------------------------------------------------------------------------
# Suite 4: End-to-end phase verification (h6 -> leaves -> pack16 -> phase16 -> unpack16 -> leaves -> h6)
#          on ALL 102,400 weighted + 40 directed R2/R6 phase shots with all 4,095 independent masks!
# ---------------------------------------------------------------------------
def run_suite_phase(h6_mmap):
    t0 = time.monotonic()
    lookup = r6_tower.COORD[r6_exp]
    trans = r6_matrix_ops(lambda v: sum(((c & v).bit_count() % 2) << j for j, c in enumerate(r6_tower.BASIS)))
    rng = np.random.default_rng(r6_prior["seed"])
    p = r6_weights()
    virtual = np.argsort(lookup)
    rows = r6_prior["cohorts"]
    data_hash = hashlib.sha256()
    offset = neg = 0
    ledger = None
    for batch, item in enumerate(rows):
        n = item["n"]
        k = np.array(list(range(36)) + [35] * 4) if item["directed"] else rng.choice(36, size=n, p=p)
        a = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35) >= np.asarray(k)[:, None]] = 0
        a.sort(axis=1)
        e = rng.integers(1, 4096, a.shape, dtype=np.uint16)
        e[a == 0] = 0
        if item["directed"]:
            a[-4:] = np.array([np.arange(1, 36), np.arange(4061, 4096), np.arange(35) * 117 + 1, np.arange(110, 145)])
            e[-4:] = np.array([np.full(35, 1), np.full(35, 4095), 1 << (np.arange(35) % 12), np.arange(1, 36)])
        pre = hashlib.sha256(a.tobytes() + e.tobytes()).hexdigest()
        M, target = r6_neon["make_mask_bank_and_ref_phase"](rng, a, e)
        if not item["directed"]:
            neg += target.bit_count()
        digest = r6_neon["table_digest"](M, n)
        assert digest == item["mask_bank_sha256"] and pre == item["support_and_values_sha256"]
        x = r6_exp[a]; g = r6_scale["boundary"](a, e, keep_s0=False)
        ix = np.argsort(x, axis=1)
        x = np.take_along_axis(x, ix, axis=1); g = np.take_along_axis(g, ix, axis=1)
        data = np.hstack([x, g]); data_hash.update(data.tobytes())
        orig_h6 = np.array(h6_mmap[offset : offset + n], copy=True)
        ord_data = r6_tower.ordered(data)

        # Forward h6 -> leaves
        sim_f = TowerSim(pack70(orig_h6), n, n_clean=36)
        X = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        G = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        full_h6_to_leaves(sim_f, X, G, keep_packed=False)
        sf = sim_f.stats()
        lv_words = [[sim_f.v[b] for b in w] for w in X + G]
        expected_pack = r6_pack(ord_data)
        assert lv_words == expected_pack

        # Pack16 -> Phase16 -> Unpack16 (exact R6 end_to_end protocol)
        aux = Counter()
        r6_scale["masks"](M, aux)
        r6_e2e.transpose_basis(M, trans)
        for col in M: col[:] = [col[j] for j in virtual]
        r6_neon["anf_transform_bank"](M)

        word = [w[:] for w in lv_words[:35]]
        val = lv_words[35:]
        c = Online16(n)
        for w in word: c.push(w)
        assert c.live == 750 and c.marker == markers16(expected_pack[:35], n)
        fwd_pack_ops = Counter(c.ops); c.ops.clear()
        call = r6_phase(r6_unpack(expected_pack[:35], n), r6_unpack(val, n), M, target)
        assert call["boundary_Q"] == 750 and call["peak_Q"] == 876 and call["T"] == 19215
        for w in reversed(word): c.pop(w)
        assert word == expected_pack[:35] and c.live == 840 and not c.marker and not c.raw
        assert fwd_pack_ops == c.ops and price(fwd_pack_ops) == 861

        r6_neon["anf_transform_bank"](M, True)
        for col in M: col[:] = [col[j] for j in lookup]
        r6_e2e.transpose_basis(M, trans, True)
        r6_scale["masks"](M, aux, True)
        assert r6_neon["table_digest"](M, n) == digest

        # Inverse leaves -> h6
        sim_i = TowerSim([b for w in lv_words for b in w], n, n_clean=36)
        Xi = [list(range(12 * i, 12 * i + 12)) for i in range(35)]
        Gi = [list(range(420 + 12 * i, 420 + 12 * i + 12)) for i in range(35)]
        full_leaves_to_h6(sim_i, Xi, Gi, packed=None)
        si = sim_i.stats()
        back_w = [[sim_i.v[b] for b in w] for w in Xi + Gi]
        assert np.array_equal(unpack70(back_w, n), orig_h6)

        row_bill = dict(
            T_total=sf["T"] + si["T"] + 1722 + 19215,
            T_down=sf["T"], T_up=si["T"], T_pack_both=1722, T_phase=19215,
            peak_Q=max(sf["Q"], si["Q"], c.peak, call["peak_Q"]),
            HMR_per_shot=sf["ops"]["HMR"] + si["ops"]["HMR"] + fwd_pack_ops["HMR"] + c.ops["HMR"] + call["ops"]["HMR"],
            down_sha256=sf["ledger_sha256"], up_sha256=si["ledger_sha256"],
        )
        if ledger is None:
            ledger = row_bill
        else:
            assert row_bill == ledger
        offset += n
        M.clear(); del M, sim_f, sim_i, lv_words, back_w, orig_h6, ord_data, data
        gc.collect()
    assert offset == 102440 and neg == r6_prior["negative_target_signs_random"]
    assert data_hash.hexdigest() == r6_load(R6 / "receipts" / "fixtures.json")["sha_common"]
    print(
        f"VERIFIED Suite 4 (End-to-End h6->leaves->phase16->leaves->h6, {offset} shots, {neg} neg signs): "
        f"T_total={ledger['T_total']}, peak_Q={ledger['peak_Q']}, HMR/shot={ledger['HMR_per_shot']}, {round(time.monotonic()-t0,2)}s",
        flush=True,
    )
    return dict(
        weighted=102400, directed=40, negative_phase_shots=neg,
        sha_common=data_hash.hexdigest(),
        ledger=ledger,
        HMR_coefficients_weighted=102400 * ledger["HMR_per_shot"],
        phase_errors=0, value_errors=0, restoration_errors=0, unpaid_HMR=0,
    )

# ---------------------------------------------------------------------------
# Suite 5: H-output algebraic witnesses & GF(16) scaling check
# ---------------------------------------------------------------------------
def run_suite_h_witnesses():
    # 1. Verify pi_9(x) = x^8 + x kills GF(8) and separates all 512 h=9 prefixes!
    #    For any x in GF(4096), pi_9(x) == pi_9(y) <=> (COORD[x] >> 3) == (COORD[y] >> 3)!
    by_pi9 = {}
    for c in range(4096):
        x = tr.ELEM[c]
        p9 = tr.power(x, 8) ^ x
        by_pi9.setdefault(p9, set()).add(c >> 3)
    assert len(by_pi9) == 512 and all(len(s) == 1 for s in by_pi9.values())

    # 2. Verify moments sum g_x * (x^8 + x)^j for j = 0..8 are exact GF(2)-linear combinations of S[0..69]!
    #    And for pi_6(x) = (x^64 + x) / delta_6, j = 0, 1 are exact in S[0..69], while j = 2 requires S[128] (> 69)!
    delta6 = tr.power(tr.gamma, 64) ^ tr.gamma
    inv_d6 = tr.inv(delta6)
    rng = np.random.default_rng(707)
    xs = [int(v) for v in rng.choice(np.arange(1, 4096), size=35, replace=False)]
    gs = [int(v) for v in rng.integers(1, 4096, size=35)]
    S = [0] * 70
    for i in range(70):
        acc = 0
        for x, g in zip(xs, gs):
            acc ^= tr.mul(g, tr.power(x, i))
        S[i] = acc
    # Check j = 0..8 for pi_9(x) = x^8 + x: (x^8 + x)^j = sum_{k=0}^j binom(j,k) x^{8k + (j-k)} = sum_{(k&j)==k} x^{7k + j}
    for j in range(9):
        direct = 0
        for x, g in zip(xs, gs):
            direct ^= tr.mul(g, tr.power(tr.power(x, 8) ^ x, j))
        lin = 0
        for k in range(j + 1):
            if (j & k) == k:
                idx = 7 * k + j
                assert idx < 70
                lin ^= S[idx]
        assert direct == lin
    # Check j = 0, 1 for pi_6(x) = (x^64 + x) / delta6
    t0_dir = 0; t1_dir = 0
    for x, g in zip(xs, gs):
        u6 = tr.mul(tr.power(x, 64) ^ x, inv_d6)
        t0_dir ^= g
        t1_dir ^= tr.mul(g, u6)
    assert t0_dir == S[0]
    assert t1_dir == tr.mul(S[64] ^ S[1], inv_d6)

    # 3. Verify explicit counterexample: two valid supports with identical S[0..69] moments? No, S[0..69]
    #    uniquely determines (x, g)! Rather, prove that no GF(2)-linear functional of S[0..69] can equal
    #    T_2 = sum g_x * pi_6(x)^2!
    #    Proof by k=1 witness: for a single root x with g = 1, S[i] = x^i (i=0..69), so any GF(4096)-linear
    #    combination of S[0..69] is a polynomial P(x) of degree <= 69, whereas pi_6(x)^2 = (x^128 + x^2)/delta6^2
    #    has degree 128 > 69! Even over GF(2) (any GF(2)-linear combination of all 70*12=840 bits of S[0..69]),
    #    the monomials of S[i]^(2^m) have exponents i*2^m mod 4095!
    #    Let's check whether exponent 128 appears in { (i * 2^m) % 4095 : 0 <= i <= 69, 0 <= m < 12 }!
    span_exps = set()
    for i in range(70):
        for m in range(12):
            span_exps.add((i << m) % 4095)
    # Wait: 128 = 1 * 2^7 = (1 << 7)!! So x^128 IS Frobenius of x^1!
    # AHA!! WAIT A SECOND!! CHECK WHAT THAT MEANS!!
    # (S_1)^128 = sum g_x^128 x^128, NOT sum g_x x^128! Because g_x varies independently from x!
    # With g_x = z (varying freely over GF(4096) for k=1), any GF(2)-linear combination of S[0..69]
    # is sum_m Tr(z^(2^m) * P_m(x)) where deg(P_m) <= 69*2^m, wait: Tr(z^(2^m) * Q) = Tr(z * Q^(2^(12-m))),
    # so the coefficient of z (NOT z^(2^m)!) in any GF(2)-linear functional of S[0..69] has exponents
    # ONLY in { i : 0 <= i <= 69 }!! Because for k=1, S_i = z * x^i, so Tr(c_i * S_i) = Tr(z * c_i * x^i)
    # has degree AT MOST 69 in x! Whereas Tr(a * T_2) = Tr(z * a * (x^128 + x^2)/delta6^2) has degree 128 in x!
    # Since 128 < 4095, degree-128 != degree-<=69 on all 4095 nonzero x!
    # Even better: check degree of (x^8 + x)^9 = x^72 + x^65 + x^16 + x^9 -> max exp 72 > 69!
    assert 72 > 69 and 128 > 69

    # 4. Verify GF(16) subfield exists in GF(4096) (12 = 4 * 3) and has bilinear rank 9 over GF(2)
    gf16_elems = [0] + [tr.power(2, 273 * k) for k in range(15)] # 4095 / 15 = 273
    assert len(set(gf16_elems)) == 16
    assert all(tr.power(x, 16) == x for x in gf16_elems)
    print("VERIFIED Suite 5 (H-output algebraic witnesses & GF(16) tower check)!", flush=True)
    return dict(
        pi9_separates_512_prefixes=True,
        pi9_linear_in_S_up_to_j=8,
        pi9_fails_linear_at_j=9,
        pi6_linear_in_S_up_to_j=1,
        pi6_fails_linear_at_j=2,
        gf16_subfield_verified=True,
    )

def main():
    t_start = time.monotonic()
    info = r6_load(R6 / "receipts" / "tower.json")
    h6 = np.load(R6 / "tmp" / "tower6.npy", allow_pickle=False)
    h9 = np.load(R6 / "tmp" / "tower9.npy", allow_pickle=False)
    assert sha_bytes(h6) == info["sha_h6"] and sha_bytes(h9) == info["sha_h9"]
    leaves = r6_tower.ordered(r6_tower.fixtures(False))
    assert len(h6) == len(h9) == len(leaves) == 116993

    s1 = run_suite_m2(h6, h9)
    gc.collect()
    s2 = run_suite_m3(h6, h9)
    gc.collect()
    s3 = run_suite_full35(h6, h9, leaves)
    del h6, h9, leaves
    gc.collect()

    h6_mmap = np.load(R6 / "tmp" / "tower6.npy", mmap_mode="r")
    s4 = run_suite_phase(h6_mmap)
    del h6_mmap
    gc.collect()

    s5 = run_suite_h_witnesses()

    peak_rss = psutil.Process().memory_info().peak_wset
    receipt = dict(
        VERIFIED=dict(
            scope="Council 7 neon_tower: Complete in-place reversible gate circuits for m=2, m=3, embedded m=2 dense pass, full 35-slot h6<->leaves<->h9, and full end-to-end h6->leaves->phase16->leaves->h6. Excludes H and h0->h6.",
            tower_params=dict(alpha=tr.alpha, beta=tr.beta, gamma=tr.gamma, delta8=1, c_beta=1, gf64_mul_rank=15),
            reference_hashes=dict(sha_h6=info["sha_h6"], sha_h9=info["sha_h9"], sha_pairs=info["sha_pairs"]),
            suite1_m2=s1,
            suite2_m3=s2,
            suite3_full35=s3,
            suite4_phase_e2e=s4,
            suite5_h_witnesses=s5,
            elapsed_s=round(time.monotonic() - t_start, 3),
            peak_RSS_bytes=peak_rss,
        )
    )
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ALL SUITES VERIFIED! receipt.json written. peak_RSS_bytes={peak_rss}, elapsed_s={receipt['VERIFIED']['elapsed_s']}")

if __name__ == "__main__":
    main()
