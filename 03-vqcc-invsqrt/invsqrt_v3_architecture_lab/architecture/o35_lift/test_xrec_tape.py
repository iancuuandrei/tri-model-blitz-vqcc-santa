# SPDX-License-Identifier: Apache-2.0
"""Build and verify S_lo_rec (c_into_128_rec = 0..4, 3 bits) on Tape in 5 clean wires with exact K.Sim check."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "neon58_short"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core
from short_audit import formula
from proto_test import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod,
    compute_maj, erase_maj, pay_maj, pay_prod3,
)

def build_s_lo_rec(c, T, L, carry):
    """Given U wires: T[0]=T_old[0], L[0..5]=L_out, carry[0..1]=T_new[0..1], T[2..13]=T_new[2..13],
    and >= 5 clean wires in c.free, compute c_into_128_rec (3 bits: c0, c1, c2) onto 3 clean wires.
    Wait: returns (c0, c1, c2) and leaves ZERO unpaid internal HMR debts (ONLY clean output wires?
    No: to avoid deep HMR replay on c0, c1, c2, let's check exact cost of computing (c0, c1, c2)
    with all internal wires cleanly erased and ZERO unpaid debts!).
    Wait: let's verify sign == 0 right after!
    """
    ms = wbit(T[13])
    # A8 = M_new >> 5: bits 0..7 are T_new[5..12] ^ s!
    mb = [wbit(T[5 + i]) ^ ms for i in range(8)]
    mc0 = wbit(T[0]) ^ wbit(carry[0])  # c0 = T_old[0] ^ T_new[0]

    # --- COL 3 (wt 8): 7 pure data bits -> 3 carries (k3a, k3b, k3c) -> v3_0 @16, v3_1 @32 ---
    r3 = [
        CONST ^ mb[0] ^ mb[7],
        CONST ^ mb[1] ^ mb[6],
        CONST ^ mb[2] ^ mb[5],
        CONST ^ mb[3] ^ mb[4],
        CONST ^ wbit(L[3]),
        mb[6] ^ ms ^ CONST,  # b6 ^ ~s
        ms,                  # s
    ]
    s3_1 = r3[0] ^ r3[1] ^ r3[2]
    s3_2 = r3[3] ^ r3[4] ^ r3[5]
    k3a = compute_maj(c, r3[0], r3[1], r3[2])        # 1 AND (1 live)
    k3b = compute_maj(c, r3[3], r3[4], r3[5])        # 1 AND (2 live)
    k3c = compute_maj(c, s3_1, s3_2, r3[6])          # 1 AND (3 live)
    v3_1 = compute_maj(c, wbit(k3a), wbit(k3b), wbit(k3c))  # 1 AND (4 live)
    c.cx(k3b, k3a); c.cx(k3c, k3a)
    v3_0 = k3a
    erase_maj(c, r3[3], r3[4], r3[5], k3b)           # 0 AND (3 live)
    erase_maj(c, s3_1, s3_2, r3[6], k3c)             # 0 AND (2 live: v3_0 @16, v3_1 @32)
    # Note: v3_0 = k3a ^ k3b ^ k3c (XOR of 3 pure-data majs!) -> erases for 0.0 ANDs!
    # Helper to pay (-1)^(cond * v3_0) for 0 ANDs:
    def pay_v3_0(cond):
        pay_maj(c, r3[0], r3[1], r3[2], cond)
        pay_maj(c, r3[3], r3[4], r3[5], cond)
        pay_maj(c, s3_1, s3_2, r3[6], cond)
    def pay_lin_x_v3_0(Lmask, cond):
        # Pay (-1)^(cond * Lmask * (k3a ^ k3b ^ k3c)): 3 CCZs = 1.5 expected ANDs!
        for a, b, d in [(r3[0], r3[1], r3[2]), (r3[3], r3[4], r3[5]), (s3_1, s3_2, r3[6])]:
            pay_prod(c, Lmask, d, cond)
            pay_prod3(c, Lmask, a ^ d, b ^ d, cond)

    # --- COL 4 (wt 16): 7 pure data bits + const 1 + v3_0 -> carries at wt 32 ---
    r4 = [
        mb[0],
        CONST ^ mb[1] ^ mb[7],
        CONST ^ mb[2] ^ mb[6],
        CONST ^ mb[3] ^ mb[5],
        CONST ^ wbit(L[4]),
        mb[7] ^ ms ^ CONST,  # b7 ^ ~s
        ms,                  # s
    ]
    s4_1 = r4[0] ^ r4[1] ^ r4[2]
    s4_2 = r4[3] ^ r4[4] ^ r4[5]
    s4_3 = s4_1 ^ s4_2 ^ r4[6]
    # Note: s4_3 + v3_0 + 1 -> sum = ~(s4_3 ^ v3_0), carry k4d = s4_3 | v3_0 = 1 ^ (~s4_3 & ~v3_0)
    k4d = compute_prod(c, CONST ^ s4_3, CONST ^ wbit(v3_0))  # 1 AND (3 live: v3_0, v3_1, k4d)
    c.x(k4d)  # k4d = s4_3 | v3_0
    # Erase v3_0 NOW for 0.0 ANDs!!
    mv30 = c.hmr(v3_0); c.free_([v3_0])
    pay_v3_0(mv30)
    # Live now: 2 wires (v3_1, k4d, both at wt 32)! 3 FREE!

    # Now compute pure-data k4a, k4b, k4c (all at wt 32), compressing with v3_1, k4d!
    k4a = compute_maj(c, r4[0], r4[1], r4[2])        # 1 AND (3 live)
    v4_1 = compute_maj(c, wbit(v3_1), wbit(k4d), wbit(k4a))  # 1 AND (4 live, wt 64!)
    c.cx(k4d, v3_1); c.cx(k4a, v3_1)
    w32_a = v3_1
    erase_maj(c, r4[0], r4[1], r4[2], k4a)           # 0 AND (3 live: w32_a, v4_1, k4d)
    # Erase k4d = 1 ^ (~s4_3 & ~v3_0) = s4_3 ^ (~s4_3 & v3_0) -> 3 CCZs = 1.5 ANDs!
    mk4d = c.hmr(k4d); c.free_([k4d])
    pay_lin(c, s4_3, mk4d)
    pay_lin_x_v3_0(CONST ^ s4_3, mk4d)
    # Live now: 2 wires (w32_a @32, v4_1 @64)! 3 FREE!

    k4b = compute_maj(c, r4[3], r4[4], r4[5])        # 1 AND (3 live)
    k4c = compute_maj(c, s4_1, s4_2, r4[6])          # 1 AND (4 live)
    v4_2 = compute_maj(c, wbit(w32_a), wbit(k4b), wbit(k4c))  # 1 AND (5 live, wt 64!)
    c.cx(k4b, w32_a); c.cx(k4c, w32_a)
    erase_maj(c, r4[3], r4[4], r4[5], k4b)           # 0 AND (4 live)
    erase_maj(c, s4_1, s4_2, r4[6], k4c)             # 0 AND (3 live: w32_a @32, v4_1 @64, v4_2 @64)
    # NOTE: w32_a = v3_1 ^ k4d ^ k4a ^ k4b ^ k4c (wt 32), v4_1 & v4_2 are wt 64!

    # --- COL 5 (wt 32): 5 pure data bits + w32_a -> 2 carries at wt 64 + 1 carry at wt 128 ---
    r5 = [
        mb[1],
        CONST ^ mb[2] ^ mb[7],
        CONST ^ mb[3] ^ mb[6],
        CONST ^ mb[4] ^ mb[5],
        CONST ^ wbit(L[5]),
    ]
    s5_1 = r5[0] ^ r5[1] ^ r5[2]
    s5_2 = s5_1 ^ r5[3] ^ r5[4]
    # Live: w32_a, v4_1, v4_2 (3 live, 2 FREE!)
    # Compress (r5[0..2]) -> k5a (pure), (s5_1, r5[3], r5[4]) -> k5b (pure), (s5_2 & w32_a) -> k5c!
    k5c = compute_prod(c, s5_2, wbit(w32_a))         # 1 AND (4 live: w32_a, v4_1, v4_2, k5c)
    # Wait: how to erase w32_a cleanly?
    # w32_a = v3_1 ^ k4d ^ k4a ^ k4b ^ k4c!
    # Look! k4a, k4b, k4c are pure data (0 ANDs to pay!), k4d is 1.5 ANDs to pay, v3_1 = maj(k3a, k3b, k3c):
    # To pay (-1)^(m * v3_1) under cond m: compute k3a, k3b, k3c under cond m (3*0.5 = 1.5 ANDs),
    # pay maj(k3a,k3b,k3c) (0 ANDs!), erase k3a,k3b,k3c (0 ANDs!) -> ONLY 1.5 ANDs!
    # Wait: right now we only have 1 FREE wire, so we need 2 more wires to recompute k3a,k3b,k3c!
    # Let's FIRST compress (v4_1, v4_2, k5c) -> w64_a @64, v5_1 @128!!
    v5_1 = compute_maj(c, wbit(v4_1), wbit(v4_2), wbit(k5c))  # 1 AND (5 live! wt 128)
    c.cx(v4_2, v4_1); c.cx(k5c, v4_1)
    w64_a = v4_1
    # Erase k5c = s5_2 & w32_a! w32_a is STILL ALIVE -> and_erase = 0.0 ANDs!!
    erase_prod(c, s5_2, wbit(w32_a), k5c)            # 0 AND! (4 live: w32_a, w64_a, v4_2, v5_1)
    # Wait: now we have 1 FREE wire. What about v4_2 = maj(w32_a_old, k4b, k4c)?
    # Notice w32_a_new = w32_a_old ^ k4b ^ k4c! So w32_a_old = w32_a ^ k4b ^ k4c!
    # We have 1 FREE wire -> NOT enough to recompute both k4b and k4c yet!
    # WAIT A SECOND! Look at v4_2 BEFORE k5c!!
    # Why did we keep v4_2 alive when v4_1 + v4_2 (both at wt 64) could have been summed with k5a, k5b first?!
    # Check: if we DO NOT erase w32_a yet, just return and check how many wires we need!
    # Actually, RIGHT HERE: live = (w32_a, w64_a, v4_2, v5_1) = 4 wires, 1 FREE!
    # We STILL need to add k5a, k5b (both at wt 64) into (w64_a, v5_1)!
    # Let's compute k5a into the 1 FREE wire -> wait, then 5 wires full!
    # INSTEAD, ERASE v4_2 RIGHT HERE?! No, v4_2 was already XORed into w64_a and used in v5_1!
    # Wait: k4b, k4c are pure data, and v4_2 = maj(w32_a ^ k4b ^ k4c, k4b, k4c) = (w32_a & (k4b ^ k4c)) ^ (k4b & k4c)!
    # CHECK THAT IDENTITY!!
    # Let x = w32_a_old = w32_a ^ k4b ^ k4c!
    # maj(x, k4b, k4c) = (x & k4b) ^ (x & k4c) ^ (k4b & k4c)
    #                  = ((w32_a ^ k4b ^ k4c) & (k4b ^ k4c)) ^ (k4b & k4c)
    #                  = (w32_a & (k4b ^ k4c)) ^ (k4b ^ k4c) ^ (k4b & k4c)
    #                  = (w32_a & (k4b ^ k4c)) ^ (k4b | k4c) !!
    # WAIT A SECOND!! CHECK THAT!!
    #   k4b=0, k4c=0: x=w32_a -> maj(x,0,0)=0; RHS = 0 ^ 0 = 0!
    #   k4b=1, k4c=0: x=~w32_a -> maj(~w32_a,1,0)=~w32_a; RHS = w32_a ^ 1 = ~w32_a!
    #   k4b=0, k4c=1: x=~w32_a -> maj(~w32_a,0,1)=~w32_a; RHS = w32_a ^ 1 = ~w32_a!
    #   k4b=1, k4c=1: x=w32_a -> maj(w32_a,1,1)=1; RHS = 0 ^ 1 = 1!
    # YES!! v4_2 == (w32_a & (k4b ^ k4c)) ^ k4b ^ k4c ^ (k4b & k4c)!
    # So HMR(v4_2) frees v4_2 (giving 2 FREE wires!), then recompute k4b, k4c under cond mv42 (2*0.5 = 1.0 ANDs!),
    # pay CZ(w32_a, k4b^k4c) + Z(k4b) + Z(k4c) + CZ(k4b, k4c) (0 ANDs!), erase k4b, k4c (0 ANDs!) -> ONLY 1.0 AND!!
    mv42 = c.hmr(v4_2); c.free_([v4_2])
    # Now 2 FREE wires!
    tk4b = compute_maj(c, r4[3], r4[4], r4[5], cond=mv42)   # 0.5 AND
    tk4c = compute_maj(c, s4_1, s4_2, r4[6], cond=mv42)     # 0.5 AND
    c.z(tk4b, mv42); c.z(tk4c, mv42)
    c.cz(tk4b, tk4c, mv42)
    c.cx(tk4b, tk4c, mv42)
    c.cz(w32_a, tk4c, mv42)
    c.cx(tk4b, tk4c, mv42)
    erase_maj(c, s4_1, s4_2, r4[6], tk4c, cond=mv42)
    erase_maj(c, r4[3], r4[4], r4[5], tk4b, cond=mv42)
    # Live now: w32_a, w64_a, v5_1 (3 wires, 2 FREE!).
    # NOW ERASE w32_a (frees 3rd wire -> 3 FREE wires, enough to recompute k3a, k3b, k3c under cond mw32!)
    mw32 = c.hmr(w32_a); c.free_([w32_a])
    # w32_a = v3_1 ^ k4d ^ k4a ^ k4b ^ k4c!
    # Pay k4a, k4b, k4c (0 ANDs!):
    pay_maj(c, r4[0], r4[1], r4[2], mw32)
    pay_maj(c, r4[3], r4[4], r4[5], mw32)
    pay_maj(c, s4_1, s4_2, r4[6], mw32)
    # Pay k4d = s4_3 ^ (~s4_3 & v3_0) (1.5 ANDs, 0 wires!):
    pay_lin(c, s4_3, mw32)
    pay_lin_x_v3_0(CONST ^ s4_3, mw32)
    # Pay v3_1 = maj(k3a, k3b, k3c) (3*0.5 = 1.5 ANDs, uses 3 FREE wires!):
    tk3a = compute_maj(c, r3[0], r3[1], r3[2], cond=mw32)
    tk3b = compute_maj(c, r3[3], r3[4], r3[5], cond=mw32)
    tk3c = compute_maj(c, s3_1, s3_2, r3[6], cond=mw32)
    pay_maj(c, wbit(tk3a), wbit(tk3b), wbit(tk3c), mw32)
    erase_maj(c, s3_1, s3_2, r3[6], tk3c, cond=mw32)
    erase_maj(c, r3[3], r3[4], r3[5], tk3b, cond=mw32)
    erase_maj(c, r3[0], r3[1], r3[2], tk3a, cond=mw32)
    # Live now: 2 wires (w64_a @64, v5_1 @128)! 3 FREE!

    # Finish Col 5's pure-data carries k5a, k5b (both @64) and compress with w64_a -> w64_tot @64, v5_2 @128!
    k5a = compute_maj(c, r5[0], r5[1], r5[2])        # 1 AND (3 live)
    k5b = compute_maj(c, s5_1, r5[3], r5[4])         # 1 AND (4 live)
    v5_2 = compute_maj(c, wbit(w64_a), wbit(k5a), wbit(k5b))  # 1 AND (5 live! wt 128)
    c.cx(k5a, w64_a); c.cx(k5b, w64_a)
    erase_maj(c, r5[0], r5[1], r5[2], k5a)           # 0 AND (4 live)
    erase_maj(c, s5_1, r5[3], r5[4], k5b)            # 0 AND (3 live: w64_a @64, v5_1 @128, v5_2 @128)

    # --- COL 6 (wt 64): 4 pure data bits (b2, ~(3^7), ~(4^6), ~c0) + w64_a -> 2 carries at wt 128! ---
    r6 = [
        mb[2],
        CONST ^ mb[3] ^ mb[7],
        CONST ^ mb[4] ^ mb[6],
        CONST ^ mc0,
    ]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]
    k6a = compute_maj(c, r6[0], r6[1], r6[2])        # 1 AND (4 live, wt 128)
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))   # 1 AND (5 live, wt 128)
    # NOW WE HAVE (v5_1, v5_2, k6a, k6b) = 4 BITS AT WT 128 WHOSE SUM == c_into_128_rec (0..4)!!
    # Plus w64_a still needs to be erased (currently 5 live)!
    return (v5_1, v5_2, k6a, k6b, w64_a)

def test():
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6; L = p_u & 63
    h = H[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64); M_new = np.where(T_new < 0, ~T_new, T_new); A8 = M_new >> 5
    b = [(A8 >> i) & 1 for i in range(8)]
    c0 = q & 1
    r3 = (1-(b[0]^b[7])) + (1-(b[1]^b[6])) + (1-(b[2]^b[5])) + (1-(b[3]^b[4])) + (1-((L_out>>3)&1)) + (b[6]^(1-s)) + s
    r4 = b[0] + (1-(b[1]^b[7])) + (1-(b[2]^b[6])) + (1-(b[3]^b[5])) + (1-((L_out>>4)&1)) + (b[7]^(1-s)) + s + 1
    r5 = b[1] + (1-(b[2]^b[7])) + (1-(b[3]^b[6])) + (1-(b[4]^b[5])) + (1-((L_out>>5)&1))
    r6 = b[2] + (1-(b[3]^b[7])) + (1-(b[4]^b[6])) + (1 - c0)
    expect = (8*r3 + 16*r4 + 32*r5 + 64*r6) >> 7

    # Wire layout: T=[0..13] (with T[1] CLEAN!), L=[14..19], carry=[20,21], v=[22..27], k=[28..30], free=[31..34, 1]
    c = core.Tape(35)
    c.reclaim(range(22, 31))
    c.free_([1])  # T[1] is clean on reverse entry -> 5 clean wires!
    assert len(c.free) == 5
    c.tag("S_LO_REC")
    outs = build_s_lo_rec(c, list(range(14)), list(range(14, 20)), [20, 21])
    v5_1, v5_2, k6a, k6b, w64_a = outs
    print(f"Built S_lo_rec! peak={c.peak}, exp_ANDs={c.toffolis_exp()}, live_free={len(c.free)}")

    sl = slice(0, 65536)
    sim = core.K.Sim(len(p_u[sl]), 35, seed=456)
    sim.set_word(range(14), T_new[sl])
    sim.q[0] = (T[sl] & 1).astype(bool)     # T[0] = T_old[0]
    sim.q[1] = False                        # T[1] = 0 (clean!)
    sim.set_word(range(14, 20), L_out[sl])
    sim.set_word([20, 21], T_new[sl] & 3)
    sim.run(c.ops)
    got = (sim.q[v5_1].astype(np.int64) + sim.q[v5_2].astype(np.int64)
           + sim.q[k6a].astype(np.int64) + sim.q[k6b].astype(np.int64))
    assert np.array_equal(got, expect[sl]), f"mismatch={np.sum(got != expect[sl])}"
    assert not sim.sign.any(), f"NONZERO SIGN COUNT: {np.sum(sim.sign)}"
    print("EXACT VALUE AND ZERO RESIDUAL SIGN VERIFIED ON 65536 LEGAL P!!")

if __name__ == "__main__":
    test()
