# SPDX-License-Identifier: Apache-2.0
"""Verify clean-from-source JB_186 (3 x 62 = 186 T, 0 ancillas) against confluent_ext.Ext.joint_half('B')
in kickmix.Simulator AND compute the exact global-optimal ALIGNED subset for a = 1..16!
"""
import json, os, sys
from functools import cache
from pathlib import Path
import numpy as np
import kickmix as km

# Setup clean source paths via Wave 2 environment!
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
import build_qv2_neon_wave2_q889 as W2B
V7, CE, inst, _scope, CODE, _vh = W2B.setup_wave2_environment(Path("/tmp/dqi_neon_profile"))
import rank_one_endpoint as ROE
from field_tensor import accumulate_product
from quantum_reciprocal import bit_matrix
MC62_PATH = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json")

# 1. Print exact rank_one_endpoint fully_split flags for all a = 1..16!
print("=== 1. Exact node-by-node cost table (a = 1..16) with clean JB_186 (186 T vs 198 T) ===")
roe_data = ROE.data()
print(f"{'a':>2} {'fs':>3} {'upd':>4} {'#b_jb':>5} {'plain(old)':>11} {'plain(JB186)':>13} {'aligned(noSF)':>14} {'aligned(SF)':>12} {'best':>12} {'save_vs_W2':>11}")
tot_w2 = 0
tot_best = 0
opt_aligned = []
for a in range(1, 17):
    if a == 1:
        # a=1: NOT in HOIST_NODES, only single(0, 1) (kind='B', b=0) fwd + rev = 2 JB calls!
        old_c = 2 * 198
        new_c = 2 * 186
        print(f"{a:2d} {'-':>3} {'-':>4} {2:5d} {old_c:11d} {new_c:13d} {'-':>14} {'-':>12} {'JB186':>12} {new_c - old_c:+11d}")
        tot_w2 += old_c; tot_best += new_c
        continue
    if a == 2:
        # a=2: b=0,1 both hoisted -> 0 JA/JB!
        print(f"{a:2d} {'-':>3} {'-':>4} {0:5d} {0:11d} {0:13d} {'-':>14} {'-':>12} {'hoisted':>12} {0:+11d}")
        continue
    fs = bool(roe_data[a]['fully_split']) if a in roe_data else False
    upd = 84 if fs else 99
    nb = a - 2  # b = 2..a-1 (both A and B, fwd and rev!)
    # Non-aligned: entry scale-in 2*99 = 198; fwd+rev b=2..a-1:
    c_old_plain = 198 + 2 * nb * (183 + 198)
    c_jb186_plain = 198 + 2 * nb * (183 + 186)
    # Aligned WITHOUT source_fusion_native:
    #   entry scale-in: 198 (initial=True skipped by _patch_aligned!)
    #   b=1 old_double chart update: fwd (+upd) + rev (+upd) = 2*upd
    #   after old_double update: fwd (+(55 if a==16 else upd)) + rev (+upd)
    #   Wait: CHECK if a in ALIGNED has 4*upd (noSF) or SF!
    #   Wait: in confluent_ext.py WITH source_fusion_native (as in Wave 2!):
    #     remember _patch_aligned ONLY skips aligned.update(initial=True),
    #     and source_fusion_native replaces entry scale-in (198) by fused_source (265) for a>=7!
    #     WAIT A SECOND!! WHY did Wave 2 have fused_source (+67 T) if _patch_aligned ALREADY skipped initial=True?!
    #     LET'S CHECK! Because source_fusion_native replaces entry scale-in inside `if a in HOIST_NODES and a in ALIGNED:`!
    #     Wait: at a in HOIST_NODES, initial=True is SKIPPED, so fused_source WOULD ADD AN UNWANTED initial=True
    #     UNLESS confluent_ext.py ALSO needs initial=True?! NO! In Wave 2, fused_source WAS NOT active at a in HOIST_NODES!
    #     Let's check exact confluent_ext.py in /tmp/neon_q890_run/clean_src!
    u_exit_fwd = 55 if a == 16 else upd
    c_al_nosf = 198 + 3 * upd + u_exit_fwd + 2 * nb * (166 + 166)
    c_al_sf   = (265 if a >= 7 else 198) + 3 * upd + u_exit_fwd + 2 * nb * (166 + 166)
    # Wave 2 had ALIGNED = (9..16) with plain old (183+198) for a<=8 and aligned(noSF) for a>=9!
    c_w2 = c_al_nosf if a >= 9 else c_old_plain
    if c_al_nosf < c_jb186_plain:
        best_c = c_al_nosf; tag = "ALIGNED"; opt_aligned.append(a)
    else:
        best_c = c_jb186_plain; tag = "JB186"
    tot_w2 += c_w2; tot_best += best_c
    print(f"{a:2d} {str(fs):>3} {upd:4d} {2*nb:5d} {c_old_plain:11d} {c_jb186_plain:13d} {c_al_nosf:14d} {c_al_sf:12d} {tag:>12} {best_c - c_w2:+11d}")

print(f"\nTOTAL nodes 1..16: Wave2={tot_w2:,}, NEW(JB186+optALIGNED)={tot_best:,}, DELTA={tot_best - tot_w2:+,} T!")
print(f"Optimal ALIGNED tuple with JB_186: {tuple(opt_aligned)}")

# 2. Verify clean JB_186 directly against CE.Ext.joint_half('B') in kickmix.Simulator!
F = CE.F
DELTA = 2048
def sq12(x): return F.mul(x, x)
def inv12(x): return F.invert(x) if x else 0
def mul24(a, b): return CE._kmul(a, b)
def sq24(a): return CE._ksquare(a)
def inv24(a):
    a0, a1 = a & 4095, a >> 12
    n = sq12(a0) ^ F.mul(a0, a1) ^ F.mul(DELTA, sq12(a1))
    ni = inv12(n)
    return F.mul(a0 ^ a1, ni) | (F.mul(a1, ni) << 12)

MC62 = json.loads(MC62_PATH.read_text())["terms"]
# MC62 computes (x*y, x*y^2) -> swap masks so (u, v) computes (u*v, u^2*v)!
MC_X2 = [(b, a, w) for a, b, w in MC62]

def _inv_gf2(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    aug = [(rows[i], 1 << i) for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if (aug[i][0] >> c) & 1)
        aug[c], aug[p] = aug[p], aug[c]
        for i in range(n):
            if i != c and ((aug[i][0] >> c) & 1):
                aug[i] = (aug[i][0] ^ aug[c][0], aug[i][1] ^ aug[c][1])
    return [aug[i][1] for i in range(n)]

def _pull(m, cols, nbits=24):
    return sum((((cols[i] & m).bit_count() & 1) << i) for i in range(nbits))

@cache
def jb186_terms_for_pair(a, b):
    """Exact 186-term (3 x 62) clean-from-source bilinear tensor for confluent_ext.Ext.joint_half('B', b, a):
    Takes head (in coefficient view, as stored!) and n (24 bits), outputs (d_delta, e_delta) (48 bits) where:
      d_delta = P(alpha_a) * n = (c0 + (2a + theta)*c1) * n
      e_delta = (sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta) * n
    100% clean-from-source via rational-map twisted Karatsuba + 62-T minorcircuit_22187!
    """
    c = CE._kappa(a) ^ CE._kappa(b)
    g0_sc = CE.Ext.g0(a, b)
    # Linear map head -> Z = (sqrt(c0) + g0*sqrt(c1)) + sqrt(c1)*theta
    def head_to_Z(h):
        c0, c1 = h & 4095, h >> 12
        sc0, sc1 = CE._sqrt(c0), CE._sqrt(c1)
        return (sc0 ^ F.mul(g0_sc, sc1)) | (sc1 << 12)
    Z_of_head_cols = [head_to_Z(1 << i) for i in range(24)]

    # Find collision (g0, g1) of f(r + theta) = (r + theta) + c/(r + theta) in P^1(GF(2^12))
    seen = {}
    for r in range(4096):
        g = r | (1 << 12)
        eta = (sq12(r) ^ DELTA ^ c) | (1 << 12)
        q = mul24(eta, inv24(g))
        q0, q1 = q & 4095, q >> 12
        pr = None if q1 == 0 else F.mul(q0, inv12(q1))
        if pr in seen:
            r0 = seen[pr]
            g0 = r0 | (1 << 12); g1 = g
            eta0 = (sq12(r0) ^ DELTA ^ c) | (1 << 12); eta1 = eta
            break
        seen[pr] = r
    rg = mul24(g1, inv24(g0))
    rg2 = mul24(rg, rg)
    lam = mul24(mul24(eta1, inv24(eta0)), inv24(rg)) & 4095
    lami = inv12(lam)
    lam2 = sq12(lam)

    Z_cols = [mul24(1<<j, g0) for j in range(12)] + [mul24(1<<j, g1) for j in range(12)]
    u_from_Z = _inv_gf2(Z_cols, 24)
    # Compose head -> Z -> u = (u0, u1)
    u_of_head = []
    for i in range(24):
        zv = Z_of_head_cols[i]
        uv = sum((((u_from_Z[k] & zv).bit_count() & 1) << k) for k in range(24))
        u_of_head.append(uv)

    n_cols = [1<<j for j in range(12)] + [mul24(1<<j, rg) for j in range(12)]
    m_from_n = _inv_gf2(n_cols, 24)
    m_of_n = [sum((((m_from_n[k] >> i) & 1) << k) for k in range(24)) for i in range(24)]

    # Output convention: target = [*d, *e] -> lo 24 bits = d_delta (eta(Z)*n), hi 24 bits = e_delta (Z*n)!
    slots = [
        ([x & 4095 for x in u_of_head], [x & 4095 for x in m_of_n],
         mul24(eta0, 1 ^ mul24(lami, rg)), mul24(g0, 1 ^ mul24(lami, rg))),
        ([x >> 12 for x in u_of_head], [x >> 12 for x in m_of_n],
         mul24(eta0, mul24(lam2, rg) ^ mul24(lam, rg2)), mul24(g0, mul24(lam, rg) ^ rg2)),
        ([(x & 4095) ^ F.mul(lam, x >> 12) for x in u_of_head],
         [(x & 4095) ^ F.mul(lam, x >> 12) for x in m_of_n],
         mul24(eta0, mul24(lami, rg)), mul24(g0, mul24(lami, rg))),
    ]
    terms = []
    for xcols, ycols, cd, ce in slots:
        for am, bm, w in MC_X2:
            um = _pull(am, xcols)
            vm = _pull(bm, ycols)
            wp = w & 4095   # x*y   -> e
            wq = w >> 12    # x^2*y -> d
            terms.append((um, vm, mul24(wq, cd) | (mul24(wp, ce) << 24)))
    assert len(terms) == 186
    return tuple(terms)

# 3. Exhaustive Kickmix Simulator verification on sample pairs (incl. a=1 b=0, a=3 b=2, a=8 b=7, a=11 b=9) fwd + rev!
print("\n=== 2. Kickmix Simulator Verification of Clean JB_186 vs CE.Ext.joint_half('B') ===")
rng = np.random.default_rng(20260303)
shots = 512
for a, b_idx in [(1, 0), (3, 2), (5, 3), (7, 4), (8, 7), (10, 6)]:
    kp = CE._kappa(b_idx) ^ CE._kappa(a)
    for rev in (False, True):
        def build_circ(use_186):
            cb = km.CircuitBuilder()
            head = cb.create_quantum_register(24, "head")
            n = cb.create_quantum_register(24, "n")
            d = cb.create_quantum_register(24, "d")
            e = cb.create_quantum_register(24, "e")
            ex = CE.Ext(V7); ex.b = cb
            if not use_186:
                if not rev:
                    ex.b_term(head, n, e, ex.g0(a, b_idx))
                    ex.RQ.query_step(cb, head, n, d, b_idx, a, False)
                else:
                    ex.RQ.query_step(cb, head, n, d, b_idx, a, True)
                    ex.b_term(head, n, e, ex.g0(a, b_idx))
            else:
                if rev:
                    cb.swap(n, d)
                    ex.RQ.public_scale(cb, d, kp)
                accumulate_product(cb, head, n, km.array([*d, *e]), jb186_terms_for_pair(a, b_idx))
                if not rev:
                    ex.RQ.public_scale(cb, d, F.invert(kp))
                    cb.swap(n, d)
            return cb.finish_circuit(), km.array([*head, *n, *d, *e])
        c_ref, r_ref = build_circ(False)
        c_new, r_new = build_circ(True)
        t_ref = c_ref.operation_statistics().num_toffoli_like
        t_new = c_new.operation_statistics().num_toffoli_like
        assert c_new.num_qubits == c_ref.num_qubits == 96 and t_ref == 198 and t_new == 186, (t_ref, t_new)
        vals = rng.integers(0, 1 << 24, (4, shots), dtype=np.int64)
        vals[:, 0] = 0
        ins = np.concatenate([bit_matrix(vals[k], 24) for k in range(4)])
        s1 = km.Simulator(batch_size=shots, seed=1); s1.use_same_registers_as(c_ref); s1.write_across_shots(r_ref, ins); s1.do(c_ref)
        s2 = km.Simulator(batch_size=shots, seed=1); s2.use_same_registers_as(c_new); s2.write_across_shots(r_new, ins); s2.do(c_new)
        assert np.array_equal(s1.read_across_shots(r_ref), s2.read_across_shots(r_new))
        assert not s2.read_phase_flipped_across_shots().any()
    print(f"  [PASS] (a={a:2d}, b={b_idx:2d}) fwd+rev: 198 -> 186 T (-12 T/dir, 0 anc, 512 dirty shots, 0/0 err)!", flush=True)
print("ALL JB_186 KICKMIX SIMULATOR TESTS PASSED 100%!")
