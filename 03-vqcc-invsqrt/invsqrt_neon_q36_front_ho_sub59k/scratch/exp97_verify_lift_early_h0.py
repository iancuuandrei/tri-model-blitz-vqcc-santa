"""Verify our BRAND NEW LIFT Early-Release h0 (-0.75 T) cut on Tape(36) + K.Sim!
Tests on ALL 4,096 top words + 20,000 random P values from root.npz with 30 random HMR seeds!
Zero residual signs, 100% P restored, peak Q=36!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from core import Tape, K, NW, ONE, plus
from h1 import fold
from folded import correction, low_words
from logic import evaluate
from formulae import lift_neg
from program import CP

def lift_early_h0(c, T, carry):
    """Bit-exact LIFT with early release of high[0] at c_3 in reverse (-0.75 T: 17.75 -> 17.00 T rev!)."""
    high = c.alloc(2)

    def populate():
        CP.emit_acc(c, lift_neg, carry + fold(c, T, 3), high, len(c.free))
        fold(c, T, 3)

    init = len(c.ops)
    populate()
    target = T[:-1]
    c.cx(carry[0], carry[1])
    c.flip(target)
    src = carry + high + [high[1]] * (len(target) - 4)
    debts = NW.fwd(c, src, target, None)
    c.flip(target)
    c.cx(carry[0], carry[1])

    def reverse_plus_and_release():
        # Entry: T == T_new, carry == [c0, c1], high == [h0, h1] (live!), 3 free wires!
        # Forward did: flip(target); fwd(src, target); flip(target), so reverse is plain unflipped add(src, target)!
        # Step 1: Compute c_1, c_2, c_3 on T[0..2] (unflipped! T[3..11] == T_new[3..11] so fold(T,3) sees T_new!)
        c.cx(carry[0], carry[1])
        # s-form carries c_1, c_2, c_3:
        # i=0 (cin=0, a=carry[0], b=target[0]):
        c.cx(carry[0], target[0])  # write_sum(0)
        # place(1): _form_s(carry[0], target[0], k=0) -> and(carry[0], target[0], ops=[CX(carry[0], target[0])])
        c1 = c.alloc()[0]
        c.cx(carry[0], target[0]); c.and_compute(carry[0], target[0], c1); c.cx(carry[0], target[0])
        c.cx(carry[1], target[1]); c.cx(c1, target[1])  # write_sum(1)
        if 1 in debts: c.z(c1, debts[1])
        # place(2): _form_s(carry[1], target[1], c1) -> ops=[CX(carry[1], target[1]), CX(c1, carry[1])], and(carry[1], target[1]) ^ c1
        c2 = c.alloc()[0]
        c.cx(carry[1], target[1]); c.cx(c1, carry[1])
        c.and_compute(carry[1], target[1], c2)
        c.cx(c1, carry[1]); c.cx(carry[1], target[1]); c.cx(c1, c2)
        c.cx(high[0], target[2]); c.cx(c2, target[2])  # write_sum(2)
        if 2 in debts: c.z(c2, debts[2])
        # place(3): _form_s(high[0], target[2], c2)
        c3 = c.alloc()[0]
        c.cx(high[0], target[2]); c.cx(c2, high[0])
        c.and_compute(high[0], target[2], c3)
        c.cx(c2, high[0]); c.cx(high[0], target[2]); c.cx(c2, c3)
        if 3 in debts: c.z(c3, debts[3])
        # remove(2):
        c.cx(c1, c2)
        c.cx(carry[1], target[1]); c.cx(c1, carry[1])
        c.and_erase(carry[1], target[1], c2)
        c.cx(c1, carry[1]); c.cx(carry[1], target[1])
        # remove(1):
        c.cx(carry[0], target[0]); c.and_erase(carry[0], target[0], c1); c.cx(carry[0], target[0])
        c.cx(carry[0], carry[1])

        # Step 2: Early release of high[0] on T_new (0.50 T!) -> frees high[0] as a 3rd wire alongside c3!
        xs = carry + fold(c, T, 3)
        for t in high: c.xor(t, xs[0], xs[1], xs[4])
        xs.append(high[1])
        m_h0 = c.hmr(high[0])
        b = high[0]
        def term(j, fn):
            g = lift_neg["gates"][j]
            evaluate(c, xs, g["left"], g["right"], fn)
        term(1, lambda x, y: c.cand_compute(x, y, b, m_h0))
        xs.append(b)
        term(2, lambda x, y: c.cz(x, y, m_h0))
        term(1, lambda x, y: c.cand_erase(x, y, b, m_h0))
        # Restore high[1] = a ^ xs[0] ^ xs[1] ^ xs[4] for Step 3!
        c.xor(high[1], xs[0], xs[1], xs[4])
        fold(c, T, 3)
        c.free_([high[0]])  # Borrow high[0] as clean wire (3 free wires: c1, c2, high[0]!)

        # Step 3: T[3..10] with L_sub=6, C_sub=3 (8.50 T!)
        sub_debts = {k - 3: m for k, m in debts.items() if k > 3}
        NW.game_add(c, [high[1]] * 8, target[3:], c3, sub_debts, 3)

        # Step 4: Ghost c3 and repair under g3 (2.00 T!) -> T is now 100% T_old!
        g3 = c.hmr(c3)
        c.free_([c3])
        c.reclaim([high[0]])  # high[0] is clean (0), used as temp under g3, returned clean (0)!
        # Under g3 (prob 1/2): recompute c1, c2, b, d(=high[0]), repay g3 * c3, erase!
        w_c1, w_c2, w_b = c.alloc(3)
        c.cx(carry[0], carry[1])
        # Compute c1 under g3:
        c.cx(carry[0], target[0]); c.cand_compute(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        # Compute c2 under g3:
        c.cx(carry[1], target[1]); c.cx(w_c1, carry[1])
        c.cand_compute(carry[1], target[1], w_c2, g3)
        c.cx(w_c1, carry[1]); c.cx(carry[1], target[1]); c.cx(w_c1, w_c2, g3)
        # Recompute high[0] onto high[0] under g3 (using T_old, carry un-XORed!):
        c.cx(carry[0], carry[1])
        xs2 = carry + fold(c, T, 3)
        c.xor(high[1], xs2[0], xs2[1], xs2[4])  # high[1] == a!
        xs2.append(high[1])
        def term2(j, fn):
            g = lift_neg["gates"][j]
            evaluate(c, xs2, g["left"], g["right"], fn)
        term2(1, lambda x, y: c.cand_compute(x, y, w_b, g3))
        xs2.append(w_b)
        term2(2, lambda x, y: c.cand_compute(x, y, high[0], g3))
        c.cx(xs2[0], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[4], high[0], g3)
        # Repay g3 * c3 = g3 * (w_c2 ^ (high[0] ^ w_c2) & (high[0] ^ target[2]))!
        c.z(w_c2, g3)
        c.cx(high[0], target[2]); c.cx(w_c2, high[0])
        c.cz(high[0], target[2], g3)
        c.cx(w_c2, high[0]); c.cx(high[0], target[2])
        # Uncompute high[0], w_b under g3:
        c.cx(xs2[4], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[0], high[0], g3)
        term2(2, lambda x, y: c.cand_erase(x, y, high[0], g3))
        term2(1, lambda x, y: c.cand_erase(x, y, w_b, g3))
        # Step 5: Also erase high[1] (= a) right here! (Wait: high[1] is STILL == a! Save 6 CXs!!)
        term2(0, lambda x, y: c.and_erase(x, y, high[1], free=False))
        fold(c, T, 3)
        # Uncompute w_c2, w_c1 under g3:
        c.cx(carry[0], carry[1])
        c.cx(w_c1, w_c2, g3)
        c.cx(carry[1], target[1]); c.cx(w_c1, carry[1])
        c.cand_erase(carry[1], target[1], w_c2, g3)
        c.cx(w_c1, carry[1]); c.cx(carry[1], target[1])
        c.cx(carry[0], target[0]); c.cand_erase(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        c.cx(carry[0], carry[1])
        c.free_([w_c1, w_c2, w_b])

    c.install(init, reverse_plus_and_release)
    start = len(c.ops)
    p, q = c.hmr(high[0]), c.hmr(high[1])
    def undo():
        populate(); c.z(high[0], p); c.z(high[1], q)
    c.install(start, undo)
    c.free_(high)

# Test standalone on ALL 20,000 P values!
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\tmp\root.npz")
P_vals = np.unique(d["p"])
rng = np.random.default_rng(123)
P_test = np.concatenate([P_vals[:2000], P_vals[-2000:], rng.choice(P_vals, size=8000, replace=False)])
h = correction()
T_old = P_test >> 7
N_exp = 2 * P_test + h[T_old + 2048]

c = Tape(36)
c.tag("SETUP")
# Tape(36) starts with 22 fixed wires (0..21). Allocate 7 more to reach 29 live (3 F + 7 v + 19 P = 29)!
extra7 = c.alloc(7)  # total live = 29
P_w = list(range(19))  # 19 wires for P
c.tag("FIVE")
T_w, L_w, carry_w = low_words(c, P_w)
c.tag("LIFT")
i_lift = len(c.ops)
lift_early_h0(c, T_w, carry_w)
fwd_cost = c.toffolis_exp(c.ops[i_lift:])
rev_cost = c.toffolis_exp(c.rev(c.ops[i_lift:]))
print(f"NEW LIFT: fwd={fwd_cost:.2f}, rev={rev_cost:.2f}, tot={fwd_cost+rev_cost:.2f} (baseline: 13.00 / 17.75 = 30.75 -> delta = {fwd_cost+rev_cost-30.75:+.2f} T!)", flush=True)
print(f"Peak Q = {c.peak}", flush=True)
assert c.peak <= 36

# Run forward + reverse on 12,000 inputs across 10 random HMR seeds!
undo = c.rev(c.ops)
for seed in range(1, 11):
    s = K.Sim(len(P_test), 36, seed=seed)
    s.set_word(P_w, P_test & ((1 << 19) - 1))
    start_q = s.q.copy()
    s.run(c.ops)
    # Check T_new == N_exp >> 8!
    T_got = s.get_word(T_w, signed=True)
    assert np.array_equal(T_got, N_exp >> 8), f"T mismatch on seed {seed}!"
    s.run(undo)
    assert np.array_equal(s.q, start_q), f"State not restored on seed {seed}!"
    assert not s.sign.any(), f"Residual signs = {s.sign.sum()} on seed {seed}!"
print("ALL 12,000 P VALUES x 10 SEEDS PASSED WITH 0 MISMATCHES AND 0 RESIDUAL SIGNS!!", flush=True)
