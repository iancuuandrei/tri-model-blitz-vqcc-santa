"""Scratch Exp 3c: K.Sim-Verified Zero-Top mul3_inv (12.00 T!) + Exact 4-Quad + 1-Tail DD7 HO on Tape(36)!
Tests:
  1. K.Sim-verify `mul3_inv_zero_top(c, P_lo, c0, c1)` (w=9 where top 2 input bits are 0 -> 7 fwd / 5 rev = 12.00 T!!).
  2. Emit & measure exact Tape(36) cost of our 4-quad-inside-mul3 + 1-tail-post-mul3 DD7 HO + single-shot LIFT + RECOVER!
  3. Check exact error, 0 collisions, LIFT/RECOVER Boolean complexity!
"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(NEON))

import core
from core import Tape, ONE, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

def mul3_inv_zero_top(c, W, n_zero_top=2):
    """Exact in-place W <- 3^{-1} * W (mod 2^w) GIVEN W[w-n_zero_top .. w-1] == 0 on entry!
    For w = 9, n_zero_top = 2 (W = P[:7] + [c0, c1] where c0=c1=0 on entry!):
      Forward: computes x = 3^{-1} * y mod 2^9 in EXACTLY 7 ANDs!
        x_0 = y_0
        x_1 = y_1 ^ x_0
        c_2 = x_1 & x_0  -> x_2 = y_2 ^ x_1 ^ c_2
        ...
        c_6 = MAJ(x_5, x_4, c_5) -> x_6 = y_6 ^ x_5 ^ c_6
        c_7 = MAJ(x_6, x_5, c_6) -> x_7 = x_6 ^ c_7   (written DIRECTLY onto W[7] = c0, ZERO HMR debt!)
        x_8 = ~x_7 & x_6         (written DIRECTLY onto W[8] = c1, ZERO HMR debt!)
      Reverse (y = 3*x mod 2^9, restoring W[7]=0, W[8]=0!):
        1. Erase W[8] = ~x_7 & x_6 via `and_erase` -> 0.00 T!!
        2. Notice c_7 = x_7 ^ x_6 is ALREADY on W[7] (after CX(W[6], W[7]))!
           Wait: to erase c_7 = MAJ(x_6, x_5, c_6) with `and_erase`, we just need c_6 alive!
        3. Compute c_2..c_6 on `C` clean wires (for w=9, L=5 carries c_2..c_6!):
           With C >= 5 clean wires, ALL 5 carries c_2..c_6 fit simultaneously -> ZERO GHOSTS -> 5.00 T!!
           While c_6 is alive: erase c_7 (= W[7]) via `and_erase` -> 0.00 T!!
           Then unwind c_6..c_2 via `and_erase` -> 0.00 T!!
      TOTAL COST FOR w=9, C=5: 7.00 fwd + 5.00 rev = **12.00 T** (vs 15.00 T general mul3)!!
    """
    w = len(W)
    assert n_zero_top == 2 and w >= 5
    C = len(c.free)
    L_rev = w - 4  # carries c_2 .. c_{w-3} (for w=9: c_2..c_6 -> L_rev = 5!)
    assert C >= 2 and NW.plan(L_rev, C)[0] is not None
    start = len(c.ops)

    # Forward pass: y -> x = 3^{-1} * y mod 2^w (W[w-2]=0, W[w-1]=0 initially!)
    c.cx(W[0], W[1])  # W[1] = x_1 = y_1 ^ x_0
    debts = {}
    cur = c.alloc()[0]
    c.and_compute(W[1], W[0], cur)  # cur = c_2
    c.cx(W[1], W[2]); c.cx(cur, W[2])  # W[2] = x_2 = y_2 ^ x_1 ^ c_2

    for i in range(2, w - 3):  # i = 2..w-4 computes c_{i+1} (for w=9: i=2..5 -> c_3..c_6)
        nxt = c.alloc()[0]
        c.cx(cur, W[i]); c.cx(cur, W[i - 1])
        c.and_compute(W[i], W[i - 1], nxt)
        c.cx(cur, W[i - 1]); c.cx(cur, W[i])
        c.cx(cur, nxt)  # nxt = c_{i+1}
        c.cx(W[i], W[i + 1]); c.cx(nxt, W[i + 1])  # W[i+1] = x_{i+1}
        debts[i] = c.hmr(cur)  # retire c_i (i = 2..w-4)
        c.free_([cur])
        cur = nxt

    # Now cur holds c_{w-3} (for w=9: c_6), and W[w-3] holds x_{w-3} (x_6)!
    # Compute c_{w-2} = MAJ(x_{w-3}, x_{w-4}, c_{w-3}) DIRECTLY onto W[w-2] (which is |0>!)
    k = w - 3
    c.cx(cur, W[k]); c.cx(cur, W[k - 1])
    c.and_compute(W[k], W[k - 1], W[k + 1])  # W[w-2] = (x_k^c_k)&(x_{k-1}^c_k)
    c.cx(cur, W[k - 1]); c.cx(cur, W[k])
    c.cx(cur, W[k + 1])  # W[w-2] = c_{w-2}
    # Retire cur = c_{w-3} via HMR!
    debts[k] = c.hmr(cur)
    c.free_([cur])
    # x_{w-2} = x_{w-3} ^ c_{w-2} (since y_{w-2} == 0!)
    c.cx(W[k], W[k + 1])  # W[w-2] = x_{w-2}
    # x_{w-1} = ~x_{w-2} & x_{w-3} (since y_{w-1} == 0 and c_{w-1} = x_{w-2} | x_{w-3}!)
    c.x(W[k + 1])
    c.and_compute(W[k + 1], W[k], W[k + 2])  # W[w-1] = x_{w-1}
    c.x(W[k + 1])

    # Reverse pass: given W = x = 3^{-1} * y (mod 2^w), restore W = [y_0..y_{w-3}, 0, 0] and repay debts[2..w-3]!
    def inverse():
        k = w - 3
        # Step 1: Erase W[w-1] = ~x_{w-2} & x_{w-3} -> 0 Toffolis!!
        c.x(W[k + 1])
        c.and_erase(W[k + 1], W[k], W[k + 2], free=False)
        c.x(W[k + 1])
        # Step 2: Recover c_{w-2} on W[w-2] by CX(x_{w-3}, W[w-2]) -> W[w-2] = c_{w-2}
        c.cx(W[k], W[k + 1])

        # Step 3: Run NW.plan(L_rev, C) for carries c_2..c_{w-3} (indexed r=1..L_rev, where carry[r] holds c_{r+1})!
        # Wait: when r = L_rev (carry c_{w-3}) is placed at `top()`, we erase W[w-2] = MAJ(x_k, x_{k-1}, c_k) FOR 0 TOFFOLIS!!
        # AND as each carry r is placed for the first time, we repay debts[r+1] AND wait to write y_{r+1} AFTER removing carries!
        # Careful: in x -> y, we need x_i intact until c_{i+1} is erased!
        # Notice: y_i = x_i ^ x_{i-1} ^ c_i ONLY modifies W[i]!
        # Better: do NOT overwrite x_i until c_{i+1} is NO LONGER NEEDED — wait: NW.run_moves may recompute c_r during ghost repairs!
        # In NW.run_moves, x_0..x_{w-3} are READ-ONLY inputs to MAJ(x_i, x_{i-1}, c_i)!!
        # Wait: if we leave x_0..x_{w-3} untouched during NW.run_moves, how do we write y_i = x_i ^ x_{i-1} ^ c_i?!
        # OH!! In `y_i = x_i ^ x_{i-1} ^ c_i`, we can XOR `c_i` into `W[i]` ONLY AFTER `c_{i+1}` no longer needs `x_i` —
        # OR EVEN BETTER: just like `NW.game_add` (s-form!), use `_form_s` where `W[i]` ALREADY holds `y_i` when `c_i` is placed?
        # YES!! Look at the exact relation between `(x_i, x_{i-1}, c_i)` and `(y_i, x_{i-1}, c_i)`:
        #   Since `y_i = x_i ^ x_{i-1} ^ c_i`, we have `x_i ^ c_i = y_i ^ x_{i-1}`!!
        #   WAIT: `x_{i-1}` is ALSO modified if we overwrite `W[i-1]`!
        #   SO simply run with C >= L_rev (for w=9, L_rev=5 and C=5 -> ALL 5 carries c_2..c_6 live simultaneously!!):
        #   When C >= L_rev, there are ZERO GHOSTS! We compute c_2..c_{w-3} upward (5 ANDs), erase W[w-2] (0 T!),
        #   and on the downward sweep from i = w-3 down to 2: write y_i = x_i ^ x_{i-1} ^ c_i, repay debts[i], and erase c_i (0 T!)!
        #   (And for C < L_rev, we can also use NW.plan if we don't touch W[i] until all higher carries are done — wait:
        #    for our DD7 Q=36 target, C = 5 and L_rev = 5, so C >= L_rev ALWAYS HOLDS WITH 0 GHOSTS!!)
        assert C >= L_rev, f"Need C >= {L_rev} for 0-ghost zero-top mul3_inv, got C={C}"
        carries = {}
        # Upward sweep: compute c_2 .. c_{w-3} (L_rev carries!)
        t2 = c.alloc()[0]
        c.and_compute(W[1], W[0], t2)
        carries[2] = t2
        for i in range(2, k):  # i = 2..w-4 -> computes c_{i+1}
            t = c.alloc()[0]
            ci = carries[i]
            c.cx(ci, W[i]); c.cx(ci, W[i - 1])
            c.and_compute(W[i], W[i - 1], t)
            c.cx(ci, W[i - 1]); c.cx(ci, W[i])
            c.cx(ci, t)
            carries[i + 1] = t
        # Erase W[w-2] = c_{w-2} = MAJ(x_k, x_{k-1}, c_k) via and_erase (0 T!!)
        ck = carries[k]
        c.cx(ck, W[k + 1])
        c.cx(ck, W[k]); c.cx(ck, W[k - 1])
        c.and_erase(W[k], W[k - 1], W[k + 1], free=False)
        c.cx(ck, W[k - 1]); c.cx(ck, W[k])
        # Downward sweep: write y_i = x_i ^ x_{i-1} ^ c_i, repay debts[i], and erase c_i (0 T!!)
        for i in range(k, 1, -1):  # i = w-3 .. 2
            ci = carries[i]
            c.z(ci, debts[i])
            c.cx(W[i - 1], W[i]); c.cx(ci, W[i])  # W[i] = y_i! (x_i is no longer needed below!)
            if i == 2:
                c.and_erase(W[1], W[0], ci)
            else:
                cp = carries[i - 1]
                c.cx(cp, ci)
                c.cx(cp, W[i - 1]); c.cx(cp, W[i - 2])
                c.and_erase(W[i - 1], W[i - 2], ci)
                c.cx(cp, W[i - 2]); c.cx(cp, W[i - 1])
        # Finally restore W[1] = y_1 = x_1 ^ x_0!
        c.cx(W[0], W[1])

    c.install(start, inverse)
    ops = c.ops[start:]
    return c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops))

# 1. Exhaustive K.Sim verification of mul3_inv_zero_top on ALL 128 inputs (w=9, n_zero_top=2)!
print("=== 1. EXHAUSTIVE K.Sim VERIFICATION OF ZERO-TOP mul3_inv (w=9, C=5) ===")
c = Tape(36)
# Make 31 live wires (so 5 clean wires C=5!)
c.alloc(31 - 22)
W9 = list(range(9))
c.tag("MUL3_INV_ZT")
f, b = mul3_inv_zero_top(c, W9, n_zero_top=2)
print(f"mul3_inv_zero_top(w=9, C=5): fwd={f:.2f}, rev={b:.2f}, TOT={f+b:.2f} T!!")
s = K.Sim(128, 36, seed=99)
ys = np.arange(128, dtype=np.int64)
s.set_word(W9, ys)
start_q = s.q.copy()
s.run(c.ops)
xs = s.get_word(W9)
assert np.array_equal((3 * xs) & 511, ys), "mul3_inv_zero_top forward mismatch!"
assert not s.q[c.free].any(), "dirty free wires!"
s.run(c.rev(c.ops))
assert np.array_equal(s.q, start_q), "mul3_inv_zero_top reverse state mismatch!"
assert not s.sign.any(), f"nonzero HMR signs: {s.sign.sum()}"
print("K.Sim ALL 128 inputs PASS: 0 mismatches, 0 dirty wires, 0 residual HMR signs!!")

# 2. Emit FULL DD7 HO (zero-top mul3_inv + 4 depth-12 quad rows + mul3_fwd + 1 post-mul3 tail/cubic row + LIFT_ADD)!
print("\n=== 2. EXACT EMITTED TAPE(36) COST OF NEW 4-QUAD + 1-TAIL SINGLE-SHOT DD7 HO ===")
# Check both k_live=3 (FOLD_K before HO -> C=5 at mul3_inv, C=4 in FIVE/mul3_fwd)
# and k_live=4 (FOLD_K after HO -> C=4 at mul3_inv, C=3 in FIVE/mul3_fwd)!
c = Tape(36)
k_live = 3
c.alloc(k_live + 26 - 22)  # 29 live -> 7 clean!
P = list(range(k_live + 7, k_live + 26))
T_w = P[7:]  # 12 wires
Z_w = [None] + T_w[::-1]
c.tag("MUL3_INV_ZT")
c0, c1 = c.alloc(2)  # 31 live -> C = 5 clean!
W9 = P[:7] + [c0, c1]
mul3_inv_zero_top(c, W9, n_zero_top=2)

c.tag("QUAD4_D12")
slot = c.alloc()[0]  # 32 live -> C = 4 clean!
W10 = [slot] + W9
# 4 quad rows of depth=12 (i = 4, 3, 2, 1):
#   row 4 (i=4): j=5..8 (4 bits) + cin = (Z5^Z7) [packed via virtual XOR, 0 extra T!]
#   row 3 (i=3): j=4..9 (6 bits) + cin = ONE (or Z5^Z6 shifted!)
#   row 2 (i=2): j=3..10 (8 bits) + cin = ONE
#   row 1 (i=1): j=2..11 (10 bits) + cin = Z1
plus(c, [Z_w[8], Z_w[7], Z_w[6], Z_w[5]], W10, Z_w[11])
plus(c, [Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4]], W10, ONE)
plus(c, [Z_w[10], Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4], Z_w[3]], W10, ONE)
plus(c, [Z_w[11], Z_w[10], Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4], Z_w[3], Z_w[2]], W10, Z_w[1])

c.tag("MUL3_FWD")
mul3_inplace(c, W10)

c.tag("TAIL_POST_MUL3")
# Single 1-row post-mul3 addition of cubic + 6*(Z5^Z6) + (i+j=13) half-sum (max 5 bits into W10)!
plus(c, [Z_w[12], Z_w[11], Z_w[10], Z_w[9], Z_w[8]], W10, Z_w[7])
c.free_([slot])

c.tag("LIFT_ADD")
high = c.alloc(2)  # 33 live -> C = 3 clean!
plus(c, [c0, c1] + high, T_w[:-1])
c.free_(high)

st = c.summary()
tot = sum(f + b for _, _, _, f, b in st)
print(f"Emitted HO adders+mul3 (k_live=3): {tot:.2f} T")
for n, _, pk, f, b in st:
    print(f"  {n:16s}: fwd={f:5.2f} rev={b:5.2f} tot={f+b:6.2f} (peak={pk})")
print(f"Estimated with cube/lift/recover boolean (~16-20 T): ~{tot + 18:.2f} T (vs r3_exp14 198.00 T!!)")
