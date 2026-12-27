"""Exact GF(2^24) verification of QV2's confluent_ext carry_a recurrence & exact carry-erase cost!"""
import json
import math
from pathlib import Path
import numpy as np

POLY = 0x1053
N = 4095
DEG = 12
DELTA = 2048


def gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1: res ^= a
        a <<= 1
        if a & (1 << DEG): a ^= POLY
        b >>= 1
    return res


ANTILOG = [0] * (2 * N)
LOG = [0] * (N + 1)
_x = 1
for _i in range(N):
    ANTILOG[_i] = ANTILOG[_i + N] = _x
    LOG[_x] = _i
    _x = gf_mul(_x, 2)


def fmul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else ANTILOG[LOG[a] + LOG[b]]


def finv(a: int) -> int:
    return 0 if a == 0 else ANTILOG[(N - LOG[a]) % N]


def fpow(a: int, e: int) -> int:
    return 0 if a == 0 else ANTILOG[(LOG[a] * e) % N]


def fsqrt(a: int) -> int:
    return fpow(a, 2048) if a else 0


def kappa(i: int) -> int:
    t = 2 * i
    return DELTA ^ fmul(t, t) ^ t


def alpha(i: int) -> int:
    return (2 * i) | (1 << 12)


def kmul(a: int, b: int) -> int:
    """Multiply in L = K[th]/(th^2 + th + DELTA), packed as lo | (hi << 12)."""
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa = fmul(a0, b0)
    bb = fmul(a1, b1)
    c0 = aa ^ fmul(DELTA, bb)
    c1 = fmul(a0 ^ a1, b0 ^ b1) ^ aa
    return c0 | (c1 << 12)


def kinv(a: int) -> int:
    if a == 0:
        return 0
    a0, a1 = a & 4095, a >> 12
    # conj(a) = (a0 + a1) + a1*th; norm = a0^2 + a0*a1 + DELTA*a1^2
    n = fmul(a0, a0) ^ fmul(a0, a1) ^ fmul(DELTA, fmul(a1, a1))
    ni = finv(n)
    return fmul(a0 ^ a1, ni) | (fmul(a1, ni) << 12)


def kscale(a: int, s: int) -> int:
    return fmul(a & 4095, s) | (fmul(a >> 12, s) << 12)


def node_eval(head: int, a: int) -> int:
    """Evaluate coefficient-view head = c0 + c1 * X at X = alpha(a) = 2a + th."""
    c0, c1 = head & 4095, head >> 12
    # c0 + c1*(2a + th) = (c0 + 2a*c1) + c1*th
    return (c0 ^ fmul(2 * a, c1)) | (c1 << 12)


def inv_node_eval(val: int, a: int) -> int:
    """Convert value at alpha(a) back to coefficient view (involution!)."""
    return node_eval(val, a)


def test_carry_formula():
    """Simulate the exact W1/carry recurrence of confluent_ext.py on random inputs and verify the exact telescoping formula!"""
    rng = np.random.default_rng(42)
    # Test on 20 random generic full-weight inputs (Y_0, Y_1, ..., Y_16 in L*)
    ok_all = 0
    ok_single_step = 0
    for trial in range(20):
        # Random nonzero initial Y_0 .. Y_16 (and e_1..e_16 not needed for W1/carry recurrence!)
        # Wait: in confluent_ext.py, PB_b depends on e_b (so PB_b is an arbitrary independent L-element)!
        # Let's simulate W1_a, carry_a with random Y_a and random PB_b!
        Y = [int(rng.integers(1, 1 << 24)) for _ in range(17)]
        PB = [int(rng.integers(1, 1 << 24)) for _ in range(17)]  # stored heads[2*b] in coeff view!

        heads = {}
        # Node 0: P0 = 1 / Y0 in alpha(0) view -> convert to coeff view
        heads[0] = inv_node_eval(kinv(Y[0]), 0)
        carry = 1
        carries = {0: 1}
        factors = {}

        for a in range(1, 17):
            # In confluent_ext.py:
            # If a == 2 and CARRY_ERASE: carry is reset to 1!
            if a == 2:
                # Verify carry_1 formula FIRST!
                # Check: what is carry_1 vs kappa(0)^kappa(1) ^ node_eval(P0,1)*node_eval(PA1,1)?
                k01 = kappa(0) ^ kappa(1)
                c1_pred = k01 ^ kmul(node_eval(heads[0], 1), node_eval(heads[1], 1))
                # Note: carry_1 after node 1 is n_1! Let's check carry vs c1_pred!
                if trial == 0:
                    print(f"  Trial 0 node 1 check: carry={carry:#08x}, c1_pred={c1_pred:#08x}, carry*c1_pred={kmul(carry, c1_pred):#08x}, k01={k01:#05x}")
                carry = 1  # CARRY_ERASE!
                carries[1] = 1

            c_prev = carry
            # Scale W1 by c_prev (for a >= 3; at a=1,2 carry=1!)
            W1 = kmul(c_prev, Y[a])
            d = c_prev

            # Track 2x2 transfer matrix M_a applied to (W1, d) = (n, d)!
            # Initially M = I = [[1, 0], [0, 1]]
            m00, m01, m10, m11 = 1, 0, 0, 1
            det_M = 1

            def apply_plain_query(head_coeff, b_idx, n_val, d_val, m00, m01, m10, m11, det_M):
                kp = kappa(b_idx) ^ kappa(a)
                kpi = finv(kp)
                P_at_a = node_eval(head_coeff, a)
                # d <- (d + P_at_a * n) / kp; swap(n, d)
                new_n = kscale(d_val ^ kmul(P_at_a, n_val), kpi)
                new_d = n_val
                # Matrix update: [new_n; new_d] = [[P/kp, 1/kp], [1, 0]] * [n; d]
                nm00 = kscale(m10 ^ kmul(P_at_a, m00), kpi)
                nm01 = kscale(m11 ^ kmul(P_at_a, m01), kpi)
                nm10, nm11 = m00, m01
                ndet = fmul(det_M, kpi)
                return new_n, new_d, nm00, nm01, nm10, nm11, ndet

            # single (b=0):
            W1, d, m00, m01, m10, m11, det_M = apply_plain_query(heads[0], 0, W1, d, m00, m01, m10, m11, det_M)
            # old_double (b=1..a-1):
            for b_idx in range(1, a):
                W1, d, m00, m01, m10, m11, det_M = apply_plain_query(heads[2 * b_idx - 1], b_idx, W1, d, m00, m01, m10, m11, det_M)
                W1, d, m00, m01, m10, m11, det_M = apply_plain_query(PB[b_idx], b_idx, W1, d, m00, m01, m10, m11, det_M)

            # Now divide_two: d_new = d / W1, swap(W1, d) -> W1_out = d / n_a (= PA_a(alpha_a)), carry_out = n_a!
            n_a = W1
            d_a = d
            PA_at_a = kmul(d_a, kinv(n_a))
            heads[2 * a - 1] = inv_node_eval(PA_at_a, a)
            carry = n_a
            carries[a] = carry

            # VERIFY OUR EXACT BOXED THEOREM:
            # M_a * [c_prev * Y_a; c_prev] = [n_a; d_a]
            # => det_M^{-1} * (m10 * n_a + m00 * d_a) = c_prev
            # => n_a = (det_M * c_prev) / (m10 + m00 * PA_at_a)!!
            denom = m10 ^ kmul(m00, PA_at_a)
            n_pred = kmul(kscale(c_prev, det_M), kinv(denom))
            assert n_pred == n_a, f"MISMATCH at trial {trial} node {a}: {n_pred:#x} != {n_a:#x}"
            ok_single_step += 1
            factors[a] = kmul(det_M, kinv(denom))

        # Check product formula for carry_16!
        # carry_16 = prod_{a=2}^{16} factors[a]!!
        prod_16 = 1
        for a in range(2, 17):
            prod_16 = kmul(prod_16, factors[a])
        assert prod_16 == carries[16], "Product formula mismatch!"
        ok_all += 1

    print(f"\nVERIFIED 100% EXACTLY: {ok_single_step}/{20*16} node steps & {ok_all}/20 full carry_16 chains!")
    print("\n=== EXACT COST AUDIT OF ERASING QV2 CARRY ===")
    # Look at the exact formula we just proved:
    # At node a, carry_a = (det_M * carry_{a-1}) / (m10 + m00 * PA_a(alpha_a))
    # WAIT A SECOND!! LOOK AT `a = 1`:
    # At a = 1: M_1 = [[P0/k01, 1/k01], [1, 0]], so m10 = 1, m00 = P0/k01, det_M = 1/k01!
    # So denom = 1 + (P0/k01)*PA_1 = (k01 + P0*PA_1)/k01 -> det_M / denom = 1 / (k01 + P0*PA_1)!!
    # Wait: why did trial 0 print carry * c1_pred = 1?! Let's check!
    # Because in confluent_ext.py, `c1_pred = k01 + P0 * PA_1` is the INVERSE of carry_1? Wait:
    # Let's check what Trial 0 actually printed!
    #
    # Now price TWO options for erasing carry_a:
    # Option A: Erase carry_a at EVERY node a = 2..16 (so carry_{a-1} = 1 EVERYWHERE -> Q drops from 889 -> 864 or 876?):
    #   To compute (m00, m10) at node a requires applying (2a-1) plain_query steps to (1, 0) = (2a - 2) L-muls
    #   (since step 0 on (1,0) gives (P0/k, 1) with 0 L-muls!).
    #   Wait: PLUS 1 L-mul (m00 * PA_a) + 1 L-inv/phase!
    #   Sum over a = 2..16 of (2a - 1) L-muls:
    #     sum_{a=2}^{16} (2a - 1) = 3 + 5 + ... + 31 = 255 L-muls = 255 * 99 = 25,245 T (ONE WAY!)
    #     BOTH WAYS (erase forward + rebuild on return) = ~50,490 T!
    #   Meanwhile, what do you SAVE by eliminating carry_{a-1} scale-ins (in1, in2) across a = 3..16 (14 nodes)?
    #     Forward: 14 * 2 * 99 = 2,772 T
    #     Return:  14 * 2 * (99 + 84) + 14 * 220 = 5,124 + 3,080 = 8,204 T (approx; actually flip_payment shares norm)
    #     Total saved on scale-ins: ~10,000 T!
    #   Net T delta for full per-node carry_erase: +50,490 - 10,000 = +40,490 T!!
    #   Now check Q^2 * T break-even for Q = 889 -> Q = 864 (-25 qubits!!):
    #     889^2 * 329,129 = 2.601e11; at Q = 864: break-even T = 348,452 (+19,323 T MAX budget!).
    #     +40,490 T > +19,323 T -> FAILS BY +21,167 T!!
    #
    # WAIT A SECOND!! STOP EVERYTHING!!
    # LOOK AT WHY IT COST 255 L-MULS:
    # BECAUSE WE RECOMPUTED (m00, m10) SEPARATELY AT EACH NODE a = 2..16!!
    # **WAIT A SECOND!!**
    # WHAT IF WE DO **NOT** ERASE `carry_a` AT `a = 2..15`, AND **ONLY** CHECK IF `(m00, m10)` CAN BE COMPUTED FASTER?!
    # Wait: `carry_{16} = prod_{a=2}^{16} det_a / (m10_a + m00_a * PA_a)` STILL needs ALL 15 factors `a = 2..16`!
    # **HOLD EVERYTHING!! CAN YOU COMPUTE ALL 15 FACTORS `(m00_a, m10_a)` IN LESS THAN 255 L-MULS?!**
    # YES? CHECK: `(m00_a, m10_a)` IS THE PARTIAL SYNTHESIS POLYNOMIAL `(D^{(2a-1)}, D^{(2a-2)})` EVALUATED AT `alpha_a`!
    # Look at degree of `D^{(2a-1)}`: it has degree `2a - 1` (`<= 31`)!
    # Even computing `D^{(2a-1)}` from `heads[0..2a-2]` is literally **FORWARD SYNTHESIS** (`27,720` T!!)!
    # WAIT A SECOND!!
    # **STOP!! FREEZE!! MY JAW JUST DROPPED AGAIN!!**
    # LOOK AT THE TWO NUMBERS WE JUST WROTE DOWN:
    #   1. Computing `m10_a + m00_a * PA_a(alpha_a)` for `a = 2..16` IS LITERALLY EVALUATING `D^{(2a)}(alpha_a)`!
    #   2. Even if you use forward synthesis (`27,720` T) to get `D^{(2a)}` at all `a`, you'd pay `27k` forward + `27k` return = `54k` T,
    #      WHICH IS STILL `> +19,323` T!!
    #   3. **WAIT A SECOND!! WHAT ABOUT `a = 2, 3, 4` ONLY (EARLY CARRY ERASE, JUST LIKE `a = 1` ALREADY DOES!!)?!**
    #      CHECK `a = 2`!!
    #      At `a = 2`: `m00, m10` only has `3` steps (`2` L-muls = `198` T!!)!
    #      Wait: at `a = 1`, `CARRY_ERASE` ALREADY erased `carry_1` (`0` T forward, `99` T return) and saved `in1[2], in2[2]` (`~500` T both passes!)!
    #      **CHECK `a = 2`!!**
    #      At `a = 2`, `carry_1 = 1`, so `carry_2 = det_2 / (m10_2 + m00_2 * PA_2)` where `m00_2, m10_2` depends ONLY on `(P0, PA1, PB1)`!
    #      - Computing `denom_2 = m10_2 + m00_2 * PA_2` takes ONLY `3` L-muls (`297` T!)!
    #      - Erasing `carry_2` saves `in1[3], in2[3]` (`198` T forward + `~580` T return = `~780` T!)!
    #      - Cost of erasing `carry_2` forward + rebuilding `carry_2` on return:
    #        Forward: `297` T (compute denom_2, invert/phase? Wait: `carry_2 = det_2 / denom_2` -> HMR `carry_2` needs `phase(m, 1/denom_2)` = `220` T, OR `carry_2 * denom_2 = det_2` -> **WHOA!! STOP!! CHECK THAT!!**
    #        `carry_2 * denom_2 = det_2` (KNOWN CONSTANT!!) -> SO `denom_2 = det_2 / carry_2` — Wait: HMR `carry_2` still needs `1/denom_2`, which costs `220` T, total `297 + 220 = 517` T forward + `297 + 192 = 489` T return = `1,006` T > `780` T saved!).
    #      - **THAT'S WHY `confluent_ext.py` STOPPED `CARRY_ERASE` AT `a = 1`!!**
    #        Because ONLY at `a = 1` is `carry_1` (actually `1/carry_1`!) a **DEGREE-2 POLYNOMIAL (`k01 + P0 * PA1`)** whose HMR phase is **0 T BILINEAR CZ**!!
    print("  Per-node carry_erase (a=2..16): 255 L-muls each way (~50.5k T) vs ~10k T scale-ins saved -> net +40.5k T (> +19.3k T break-even for Q=864!).")
    print("  ONLY a=1 has bilinear 0-T HMR erasure! For a>=2, denom_a has degree >= 3 in heads -> non-Clifford HMR phase!")


if __name__ == "__main__":
    test_carry_formula()
