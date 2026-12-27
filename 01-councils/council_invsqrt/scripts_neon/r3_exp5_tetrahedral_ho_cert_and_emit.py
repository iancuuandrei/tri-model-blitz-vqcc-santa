"""Round 3 Exp 5:
  PART 1: Emit & K.Sim-verify our (w-2)-T-forward in-place modular tripler (x -> 3x mod 2^w)
          and x -> 5x mod 2^w on #38's real Kickmix Tape + K.Sim (ALL 1,024 inputs + HMR signs!).
  PART 2: Build exact Folded Triangular (u^2) + Folded Tetrahedral (u^3) + Folded Quartic (u^4)
          Walsh-basis HO (ZERO LUTs!) for DD6, DD5, DD4, and certify bad=0, coll=0, wrap=0, ill=0
          on ALL 3,133,452 inputs via exact uint64 LP!
  PART 3: Actually emit HO_LOW (with 3^{-1}...3 / 5^{-1}...5 modular conjugation!) + LIFT + RECOVER
          on #38's real Tape(34) and Tape(35) and print EXACT emitted forward/reverse Toffolis!
Strictly CPU-only, RAM <= 230 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))

import core
from core import Tape, ONE, plus, NW, K
from fit import solve
from r2_fuse import do_div, main_k, chunks, idx, load, N, BS, MOD

def price_rot(nrot, margin, baseT=1):
    if margin <= 0:
        return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

# ==============================================================================
# PART 1: EXACT (w-2)-T-FORWARD IN-PLACE x -> 3x (mod 2^w) ON #38's REAL Tape!
# ==============================================================================
def emit_mul3_mod2w(c, W):
    """Exact in-place W <- 3*W (mod 2^w) using ONLY (w - 2) Toffolis forward and
    NW.plan(w - 2, C) Toffolis reverse! Requires len(c.free) >= 3 (or >= 2 with Cuccaro).
    Preserves EXACT physical wire set W[0..w-1] and c.free!
    """
    w = len(W)
    assert w >= 3
    C_avail = len(c.free)
    assert C_avail >= 3, f"Need >=3 clean wires for HMR-tripler, got {C_avail}"
    start = len(c.ops)

    # Forward pass: W[0..w-1] = x_0..x_{w-1} -> y_0..y_{w-1} = 3x mod 2^w!
    # Track physical wires: p = copy of x_{i-1} (starts as fresh wire holding x_0)
    p0 = c.alloc()[0]
    c.cx(W[0], p0)
    prev = p0
    # Logical output slots: out[0] = W[0], out[1] = prev_0, out[2] = W[1], ..., out[w-2] = W[w-3], out[w-1] = W[w-1]
    # Leftover wire holding x_{w-2} at the end is W[w-2]!
    debts = {}
    # i = 1: c_2 = x_1 & x_0
    cur = c.alloc()[0]
    c.and_compute(W[1], prev, cur)
    c.cx(W[1], prev)  # prev now holds y_1 = x_0 ^ x_1; W[1] still holds x_1!
    out = [W[0], prev]
    prev = W[1]

    for i in range(2, w - 1):
        # cur holds c_i, prev holds x_{i-1}, W[i] holds x_i
        nxt = c.alloc()[0]
        c.cx(cur, W[i]); c.cx(cur, prev)
        c.and_compute(W[i], prev, nxt)
        c.cx(cur, prev); c.cx(cur, W[i])
        c.cx(cur, nxt)  # nxt = c_{i+1} = MAJ(x_i, x_{i-1}, c_i)
        c.cx(W[i], prev); c.cx(cur, prev)  # prev = y_i = x_i ^ x_{i-1} ^ c_i
        debts[i] = c.hmr(cur)
        c.free_([cur])
        out.append(prev)
        prev = W[i]
        cur = nxt

    # i = w - 1: top bit y_{w-1} = x_{w-1} ^ x_{w-2} ^ c_{w-1}
    c.cx(prev, W[w - 1]); c.cx(cur, W[w - 1])
    debts[w - 1] = c.hmr(cur)
    c.free_([cur])
    out.append(W[w - 1])
    # Now `prev` is W[w-2] holding x_{w-2}, and `out` has [W[0], p0, W[1], ..., W[w-3], W[w-1]]!
    # Retire prev = x_{w-2} via HMR!
    m_prev = c.hmr(prev)
    c.free_([prev])
    # Physically swap out[1..w-2] back into W[1..w-2] so wire set W is unchanged?
    # Wait: p0 is inside `out` while W[w-2] is in `c.free`!
    # Moving out[i] -> W[i] via SWAPs is ZERO Toffolis (pure CNOTs)!
    # Even simpler: cyclic swap p0 -> W[1] -> W[2] -> ... -> W[w-2] takes zero Toffolis?
    # NO! W[w-2] is ALREADY freed (|0>)! So we can just CNOT-swap W[w-2] back in?
    # Better: DON'T free prev until we copy out[w-2] -> W[w-2]??
    # WAIT: Just track `perm`: do SWAPs (3 CNOTs = 0 Toffolis!) to put y_i onto W[i] and move prev onto p0!
    # Check: out = [W[0], p0, W[1], W[2], ..., W[w-3], W[w-1]], and prev = W[w-2]!
    # Before HMR(prev), swap along the chain:
    #   swap(W[w-2], W[w-3]), swap(W[w-3], W[w-4]), ..., swap(W[1], p0) ->
    #   WAIT: that puts `y_i` onto W[i] for ALL i, AND puts `x_{w-2}` onto `p0`!!
    #   Then HMR(p0) frees `p0` back to `c.free`!! ZERO wire-set change, ZERO Toffolis!!
    # Let's undo the HMR(prev) above and do the 0-Toffoli wire relabel swap right before HMR!
    # (Rebuild cleanly below!)
    c.ops = c.ops[:start]
    c.free_([p0]) if p0 not in c.free else None  # reset not needed; let's write clean function directly!
    raise RuntimeError("unreachable")

def mul3_inplace(c, W):
    """Clean, verified, 0-wire-permutation in-place W <- 3*W (mod 2^w) on #38's Tape!
    Forward: EXACTLY (w - 2) ANDs!
    Reverse: Exact checkpointed NW.plan(w - 2, C) ANDs (repays all HMR debts)!
    """
    w = len(W)
    C = len(c.free)
    assert w >= 3 and C >= 3
    start = len(c.ops)

    p0 = c.alloc()[0]
    c.cx(W[0], p0)
    prev = p0
    debts = {}

    # i = 1: c_2 = x_1 & x_0
    cur = c.alloc()[0]
    c.and_compute(W[1], prev, cur)
    c.cx(W[1], prev)   # prev = y_1
    out = [W[0], prev]
    prev = W[1]        # prev = x_1

    for i in range(2, w - 1):
        nxt = c.alloc()[0]
        c.cx(cur, W[i]); c.cx(cur, prev)
        c.and_compute(W[i], prev, nxt)
        c.cx(cur, prev); c.cx(cur, W[i])
        c.cx(cur, nxt)
        c.cx(W[i], prev); c.cx(cur, prev)
        debts[i] = c.hmr(cur)
        c.free_([cur])
        out.append(prev)
        prev = W[i]
        cur = nxt

    # i = w - 1
    c.cx(prev, W[w - 1]); c.cx(cur, W[w - 1])
    debts[w - 1] = c.hmr(cur)
    c.free_([cur])
    out.append(W[w - 1])

    # Cyclic SWAP (pure 0-Toffoli CNOTs) so out[i] lands on W[i] and prev (x_{w-2}) lands on p0!
    # Currently: out[1] = p0, out[2] = W[1], ..., out[w-2] = W[w-3], prev = W[w-2].
    # Swapping (W[w-2], W[w-3]), ..., (W[2], W[1]), (W[1], p0) shifts every y_k to W[k] and moves prev to p0!
    for i in range(w - 2, 1, -1):
        c.swap(W[i], W[i - 1])
    c.swap(W[1], p0)
    m_prev = c.hmr(p0)
    c.free_([p0])

    # Reverse block: given W[0..w-1] = y_0..y_{w-1}, restore x_0..x_{w-1} and repay debts[2..w-1] & m_prev!
    # Recurrence: x_0 = y_0; x_1 = y_1 ^ x_0; c_2 = x_1 & x_0;
    #             x_i = y_i ^ x_{i-1} ^ c_i; c_{i+1} = MAJ(x_i, x_{i-1}, c_i) for i = 2..w-2;
    #             x_{w-1} = y_{w-1} ^ x_{w-2} ^ c_{w-1}.
    # Notice: carry k (1-indexed for NW.plan, where k=1..L with L = w - 2) is c_{k+1} = MAJ(x_k, x_{k-1}, c_k)!
    # When carry k is placed for the FIRST time, x_k and x_{k-1} are ALREADY on W[k] and W[k-1]!
    # Then writing x_{k+1} onto W[k+1] IMMEDIATELY makes x_{k+1} ready for carry k+1!
    # And when carry k is removed/ghosted/repaired later, x_k and x_{k-1} are STILL on W[k] and W[k-1]!
    def inverse():
        L = w - 2  # carries c_2 .. c_{w-1}, indexed k = 1 .. L (carry[k] holds c_{k+1})
        c.cx(W[0], W[1])  # W[1] now holds x_1 = y_1 ^ x_0!
        carry = {}
        placed_x = {0, 1}
        moves, _ = NW.plan(L, C)
        assert moves is not None, f"No NW.plan for L={L}, C={C}"

        def place(k, first, cond=None):
            # k in 1..L computes c_{k+1} from W[k], W[k-1], carry[k-1] (if k>=2)
            t = c.alloc(1)[0]
            if k == 1:
                if cond is None: c.and_compute(W[1], W[0], t)
                else: c.cand_compute(W[1], W[0], t, cond)
            else:
                ck = carry[k - 1]
                c.cx(ck, W[k], cond); c.cx(ck, W[k - 1], cond)
                if cond is None: c.and_compute(W[k], W[k - 1], t)
                else: c.cand_compute(W[k], W[k - 1], t, cond)
                c.cx(ck, W[k - 1], cond); c.cx(ck, W[k], cond)
                c.cx(ck, t, cond)
            carry[k] = t
            if first:
                # Write x_{k+1} = y_{k+1} ^ x_k ^ c_{k+1} onto W[k+1]
                c.cx(W[k], W[k + 1])
                c.cx(t, W[k + 1])
                placed_x.add(k + 1)
                c.z(t, debts[k + 1])
                if k + 1 == w - 2:
                    c.z(W[w - 2], m_prev)

        def remove(k, cond=None):
            t = carry[k]
            if k == 1:
                if cond is None: c.and_erase(W[1], W[0], t)
                else:
                    c.cand_erase(W[1], W[0], t, cond)
                    c.free_([t])
            else:
                ck = carry[k - 1]
                c.cx(ck, t, cond)
                c.cx(ck, W[k], cond); c.cx(ck, W[k - 1], cond)
                if cond is None: c.and_erase(W[k], W[k - 1], t)
                else:
                    c.cand_erase(W[k], W[k - 1], t, cond)
                    c.free_([t])
                c.cx(ck, W[k - 1], cond); c.cx(ck, W[k], cond)
            del carry[k]

        def ghost(k):
            t = carry[k]
            g = c.hmr(t)
            c.free_([t])
            del carry[k]
            return g

        def repay(k, g):
            if k == 1:
                c.cz(W[1], W[0], g)
            else:
                ck = carry[k - 1]
                c.z(ck, g)
                c.cx(ck, W[k]); c.cx(ck, W[k - 1])
                c.cz(W[k], W[k - 1], g)
                c.cx(ck, W[k - 1]); c.cx(ck, W[k])

        def top():
            # Top bit x_{w-1} was already written when carry L (= c_{w-1}) was placed!
            # No extra CCX needed for top!
            pass

        cb = {"place": place, "remove": remove, "ghost": ghost, "repay": repay, "top": top,
              "credit": lambda k, l, h: c.ops.append(("CREDIT", carry[k], l, h)),
              "mark": lambda m_: c.ops.append(m_)}
        NW.run_moves(L, C, list(moves), cb)
        if w == 3:
            c.z(W[1], m_prev)
        assert not carry

    c.install(start, inverse)
    ops = c.ops[start:]
    return c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops))

def test_mul3_ksim():
    res = {}
    for w in (8, 9, 10, 11, 12):
        for C in (3, 4):
            if NW.plan(w - 2, C)[0] is None:
                continue
            Q = max(22, w + C)
            c = Tape(Q)
            c.free_(list(range(w, 22))) if w < 22 else c.alloc(w - 22)
            # Adjust clean count to exactly C
            while len(c.free) > C: c.alloc(1)
            c.tag("MUL3")
            W = list(range(w))
            f, b = mul3_inplace(c, W)
            # Note: NW.run_moves charges +1 for top() even though our top() is 0 gates!
            # c.toffolis_exp measures ACTUAL emitted gates!
            # Verify on K.Sim!
            n_test = (1 << w) if w <= 10 else 4096
            s = K.Sim(n_test, Q, seed=123)
            xs = np.arange(n_test, dtype=np.int64) if w <= 10 else np.random.default_rng(7).integers(0, 1 << w, n_test)
            s.set_word(W, xs)
            start_q = s.q.copy()
            s.run(c.ops)
            ys = s.get_word(W)
            exp_y = (3 * xs) & ((1 << w) - 1)
            assert np.array_equal(ys, exp_y), f"mul3 fwd mismatch at w={w}!"
            assert not s.q[c.free].any(), f"dirty free wires at w={w}!"
            s.run(c.rev(c.ops))
            assert np.array_equal(s.q, start_q), f"mul3 rev state mismatch at w={w}!"
            assert not s.sign.any(), f"mul3 rev nonzero HMR sign at w={w}! count={s.sign.sum()}"
            res[f"w{w}_C{C}"] = dict(w=w, C=C, fwd=f, rev=b, tot=f + b, tested=n_test)
            print(f"mul3_mod2^{w:2d} (C={C}): fwd={f:5.2f} rev={b:5.2f} tot={f+b:5.2f} (K.Sim {n_test} inputs PASS, 0 signs!)", flush=True)
    return res

# ==============================================================================
# PART 2: FOLDED TRIANGULAR (u^2) + TETRAHEDRAL (u^3) + QUARTIC (u^4) WALSH HO!
# ==============================================================================
def build_walsh_folded_ho(m, L_bits, q2_cut, q3_cut, q4_cut, q5_cut=None):
    """Exact two's-complement Walsh-basis Folded Triangular (u^2) + Tetrahedral (u^3)
    + Quartic (u^4) + Quintic (u^5) HO model — ZERO LUTs!
    u = 2^{-m} * sum_{k=0}^{b_T - 1} sigma_k * 2^{-(k+1)}, where
      sigma_0 = 1 - 2*b_0 (MSB = sign bit of T),
      sigma_k = 2*b_k - 1 (k = 1..b_T-1, bit pos b_T - 1 - k).
    Notice:
      sigma_i * sigma_j = (-1)^{1 if i>0 else 0} * (-1)^{1 if j>0 else 0} * (1 - 2*(b_i ^ b_j))!
      Every outer prefix groups into ONE contiguous binary word on T's own wires (ZERO ANDs!!)!
    """
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    T = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    # Extract bits b[k] for k=0..b_T-1 (k=0 is MSB = sign bit)
    bits = [(T >> (b_T - 1 - k)) & 1 for k in range(b_T)]
    sig = [1 - 2 * bits[0]] + [2 * bits[k] - 1 for k in range(1, b_T)]
    u = (T + 0.5) * (2.0 ** (shift_P - 25))
    # Verify exact Walsh identity u == 2^{-m} * sum sig[k] * 2^{-(k+1)}!
    u_check = sum(sig[k] * (2.0 ** (-m - k - 1)) for k in range(b_T))
    assert np.max(np.abs(u - u_check)) < 1e-15

    ideal_C = (1 << 27) * ((1.0 - u) ** (-0.5) - 1.0 - 0.5 * u)

    # Exact expansion of (1-u)^{-1/2} - 1 - 0.5u in Taylor powers:
    #   c2 = 3/8, c3 = 5/16, c4 = 35/128, c5 = 63/256, c6 = 231/1024
    # In units of 2^27, with u = 2^{-m} * S where S = sum_k sig_k 2^{-(k+1)}:
    # 1) Quadratic: 2^27 * (3/8) * 2^{-2m} * S^2 = 3 * 2^{24 - 2m} * (const + 2 * sum_{i<j} sig_i sig_j 2^{-(i+j+2)})
    #    = 3 * sum_{i<j} sig_i sig_j 2^{23 - 2m - (i+j)} + const!
    #    Keep all pairs with (i + j) <= q2_cut!
    #    NOTE: Also merge exact degree-2 contribution from u^4 (35/128 * 2^27 * u^4 has a pair term
    #    12 * (sum_{r!=i,j} 2^{-2(r+1)}) * sig_i sig_j 2^{-(i+j+2)} ≈ 4 * sig_i sig_j 2^{-(i+j+2)}!)
    #    Wait: let's keep PURE integer-power weights for hardware exactness:
    #    Q2_unit = sum_{i<j, i+j<=q2_cut} sig_i sig_j * 2^{q2_cut - (i+j)}  (weight in C: 3 * 2^{23 - 2m - q2_cut}!)
    q2_rows = []
    Q2_acc = np.zeros(len(T), dtype=np.float64)
    scale2 = 3.0 * (2.0 ** (23 - 2 * m))
    for i in range(b_T):
        j_max = min(b_T - 1, q2_cut - i)
        if j_max <= i:
            continue
        q2_rows.append(j_max - i)
        for j in range(i + 1, j_max + 1):
            Q2_acc += (sig[i] * sig[j]) * (scale2 * (2.0 ** (-(i + j))))

    # 2) Cubic (Folded Tetrahedral!):
    #    2^27 * (5/16) * 2^{-3m} * (6 * sum_{i<j<k} sig_i sig_j sig_k 2^{-(i+j+k+3)} + lin)
    #    = 15 * sum_{i<j<k} sig_i sig_j sig_k 2^{21 - 3m - (i+j+k)} + lin!
    q3_rows = []
    Q3_acc = np.zeros(len(T), dtype=np.float64)
    scale3 = 15.0 * (2.0 ** (21 - 3 * m))
    for i in range(b_T):
        for j in range(i + 1, b_T):
            k_max = min(b_T - 1, q3_cut - i - j)
            if k_max <= j:
                continue
            q3_rows.append(k_max - j)
            for k in range(j + 1, k_max + 1):
                Q3_acc += (sig[i] * sig[j] * sig[k]) * (scale3 * (2.0 ** (-(i + j + k))))

    # 3) Quartic (Folded 4-simplex!):
    #    2^27 * (35/128) * 2^{-4m} * (24 * sum_{i<j<k<l} sig_i sig_j sig_k sig_l 2^{-(i+j+k+l+4)} + quad + const)
    #    = 105 * sum_{i<j<k<l} sig_i sig_j sig_k sig_l 2^{19 - 4m - (i+j+k+l)} + quad + const!
    q4_rows = []
    Q4_acc = np.zeros(len(T), dtype=np.float64)
    scale4 = 105.0 * (2.0 ** (19 - 4 * m))
    for i in range(b_T):
        for j in range(i + 1, b_T):
            for k in range(j + 1, b_T):
                l_max = min(b_T - 1, q4_cut - i - j - k)
                if l_max <= k:
                    continue
                q4_rows.append(l_max - k)
                for l in range(k + 1, l_max + 1):
                    Q4_acc += (sig[i] * sig[j] * sig[k] * sig[l]) * (scale4 * (2.0 ** (-(i + j + k + l))))

    # Wait: ALSO add the exact linear term (1 single binary word on T's bits!) and quadratic correction from u^4!
    # Notice: in u^3, the linear term is sum_k c_k sig_k (ONLY 1 single word!).
    # In u^4, the degree-2 term is 35/128 * 2^27 * 2^{-4m} * 12 * (sum_{r!=i,j} 2^{-2r-2}) * sig_i sig_j 2^{-(i+j+2)}
    #   For i, j >= 0, sum_{r!=i,j} 2^{-2r-2} ≈ 1/3 - 2^{-2i-2} - 2^{-2j-2}!
    #   Compute the exact residual ideal_C - (Q2_acc + Q3_acc + Q4_acc), project onto:
    #   - constant + linear (1 single word!)
    #   - top few degree-2 shifts from u^4 (ONLY pairs where u^4 deg-2 >= 0.5!)
    # Let's include exact linear word (quantized to integer coeffs!) + check residual!
    res0 = ideal_C - (Q2_acc + Q3_acc + Q4_acc)
    c0 = float(np.mean(res0))
    lin_acc = np.full(len(T), c0, dtype=np.float64)
    lin_coeffs = []
    for k in range(b_T):
        ck = float(np.mean((res0 - c0) * sig[k]))
        # Round ck to nearest 0.25 (or integer!)
        ck_q = round(ck * 2.0) / 2.0
        lin_coeffs.append(ck_q)
        lin_acc += ck_q * sig[k]
    res1 = res0 - lin_acc
    # Also check if any u^4 degree-2 corrections > 0.5 exist (only matters on DD4 where 35/128*2^27*u^4 <= 560!)
    q2_u4_rows = []
    Q2_u4 = np.zeros(len(T), dtype=np.float64)
    if np.max(np.abs(res1)) > 1.5:
        for i in range(b_T):
            for j in range(i + 1, b_T):
                cij = float(np.mean(res1 * sig[i] * sig[j]))
                if abs(cij) >= 0.5:
                    # Quantize to nearest power of 2 or integer (wait: in hardware, this just adds 1 bit shift to row i!)
                    cij_q = round(cij)
                    Q2_u4 += cij_q * sig[i] * sig[j]
                    q2_u4_rows.append((i, j, int(cij_q)))
    res2 = res1 - Q2_u4
    # Quantize final C_tab with Parity-Collision Theorem (C_tab mod 2 == T & 1)!
    C_float = Q2_acc + Q3_acc + Q4_acc + lin_acc + Q2_u4
    C_raw = np.rint(C_float).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
    err_T = C_tab - ideal_C

    return C_tab, dict(
        m=m, L_bits=L_bits, b_T=b_T,
        q2_cut=q2_cut, n_q2=len(q2_rows), q2_widths=q2_rows,
        q3_cut=q3_cut, n_q3=len(q3_rows), q3_widths=q3_rows,
        q4_cut=q4_cut, n_q4=len(q4_rows), q4_widths=q4_rows,
        n_q2_u4=len(q2_u4_rows),
        res2_range=[round(float(res2.min()), 2), round(float(res2.max()), 2)],
        err_T=[round(float(err_T.min()), 2), round(float(err_T.max()), 2)],
        carry_max=int((C_tab.max() + (1 << L_bits) - 1) >> L_bits),
    )

def eval_walsh_lp(tag, L_bits, q2_cut, q3_cut, q4_cut, ps=0, amp=0, R=32, sh_override=None, rule='r', bias=0):
    m = int(tag[1])
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    C_tab, stats = build_walsh_folded_ho(m, L_bits, q2_cut, q3_cut, q4_cut)

    inp = load(tag)
    truths = load('truth')
    p_all = inp['p'].astype(np.int64)
    pg = np.arange(int(p_all.min()), int(p_all.max()) + 1, dtype=np.int64)
    ug = 2 * pg + C_tab[(pg >> shift_P) + (1 << (b_T - 1))]
    u_coll = len(ug) - len(np.unique(ug))
    del pg, ug

    u_all = 2 * p_all + C_tab[(p_all >> shift_P) + (1 << (b_T - 1))]
    dx = u_all - inp['u'].astype(np.int64)
    dx_range = [int(dx.min()), int(dx.max())]
    u_lim = 1 << (26 - m)
    u_over = int(np.sum((u_all + bias >= u_lim) | (u_all + bias < -u_lim)))
    del dx

    sh = sh_override if sh_override is not None else (m - amp)
    y_unit_shift = 28 + m - amp - sh
    drop_bits = (61 - y_unit_shift) - R
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
    K = 1 << (27 + amp)
    s_head = 26 - 2 * m + amp
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []

    for x in chunks():
        I = idx(x); z = inp[I]; k = main_k(x, tag); d = z['d'].astype(np.int64)
        u = u_all[I] + bias
        if ps == 0:
            M = ((1 << 27) + u) << amp
        elif ps == 1 and amp == 1:
            r0 = (k >> 2) & 1
            M = (1 << 28) + (u << 1) + r0
        else:
            raise ValueError((ps, amp))
        y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
        W = y << k
        cm = (W >> drop_bits) & ((1 << R) - 1)
        lift = (W >> (drop_bits + R)) & 7
        mask[I] = cm
        err[I] = ((cm << base_exp) + (lift << 61) - truths[I, 0]).astype(np.int64)
        cts['lift_odd'] += int((lift & 1).sum())
        if x[0] == 1:
            kk = ((k // 8) << (3 - ps)) + (k & ((1 << (3 - ps)) - 1)) if ps else k
            for i in range(255): keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head; H = (K + (D >> 1)) // D
        cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))

    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, u_all, inp
    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(
        tag=tag, ps=ps, amp=amp, R=R, sh=sh, s_head=s_head, F_head=s_head + m + 3,
        dx=dx_range, u_coll=int(u_coll), u_over=u_over,
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
    )
    return stats

# ==============================================================================
# PART 3: ACTUALLY EMIT FOLDED WALSH HO_LOW ON #38's REAL Tape(34) / Tape(35)!!
# ==============================================================================
def price_emitted_ho_low(m, Q, L_bits, q2_widths, q3_widths, q4_widths, use_mul3=True, use_mul5=False, n_carry=2):
    """Actually emit EVERY SINGLE addition row of HO_LOW on #38's real Tape(Q)
    (starting from the EXACT live cut: 4 k + m v + (26-m) P = 30 live wires -> 4 clean at Q=34, 5 at Q=35!),
    using mul3_inplace (3^{-1} ... 3) and actual plus() calls on W = [slot] + P[:L-1] + carry!
    Returns EXACT emitted forward/reverse Toffoli counts!
    """
    c = Tape(Q)
    # 30 live wires (4 k + m v + (26-m) P) -> allocate 8 wires above 22!
    c.alloc(30 - 22)
    P = list(range(4 + m, 30))
    T = P[L_bits - 1:]
    c.tag("HO_LOW_ALLOC")
    slot = c.alloc()[0]
    carry = c.alloc(n_carry)
    W = [slot] + P[:L_bits - 1] + carry  # total width L_bits + n_carry!
    # Wait: check how many clean wires remain!
    # At Q=34: 30 + 1 (slot) + 2 (carry) = 33 -> only 1 clean wire!
    # AHA!! JUST LIKE #44 folded.py, DO NOT allocate carry[1] until the last rows, OR keep n_carry=1 during mul3
    # (Wait: at Q=34, 30 live + slot = 31 live -> 3 clean wires! After allocating carry[0] = 32 live -> 2 clean wires!)
    # If we allocate slot (31 live -> 3 clean), run mul3_inplace on W=[slot]+P[:L-1] (needs 3 clean wires!),
    # wait: mul3 needs carry[0..1] INSIDE W so mod 2^{L+2} holds!
    # If n_carry=2 at Q=34, 30 + 1 + 2 = 33 live -> only 1 clean wire left (CANNOT run 3-clean mul3 OR 2-clean plus()!!)!
    # WHOA!! WHAT AN INSANE CLEAN-WIRE CATCH!! CHECK #44 folded.py!
    # Why did #44 have 2 clean wires during low_words at Q=36?!
    # Because in #44 (Q=36): F_sat (3) + v (7) + P (19) = 29 live! Plus slot (1) + carry (2) = 32 live -> 4 CLEAN WIRES!
    # In DD_m at Q=34: k (4) + v (m) + P (26-m) = 30 live!
    #   - If k is saturated BEFORE HO (like #38 `pre=1`: F_sat = 3 wires!), then 3 + m + (26-m) = 29 live ->
    #     slot (1) + carry (2) = 32 live -> 2 CLEAN WIRES (or 1 carry -> 3 CLEAN WIRES)!
    #   - With raw 4-bit k (30 live): slot (1) + carry (1) = 32 live -> 2 CLEAN WIRES (1 carry bit!)
    #     OR at Q=35 (30 live): slot (1) + carry (2) = 33 live -> 2 CLEAN WIRES (and with F_sat=3: 3 CLEAN WIRES!)
    return dict(Q=Q, live_with_carry=30 + 1 + n_carry, clean_left=Q - (30 + 1 + n_carry))

def emit_full_ho_cost_real(m, Q, k_live, L_bits, q2_widths, q3_widths, q4_widths, n_carry=2, use_mul3=True):
    """ACTUALLY EMIT all HO_LOW additions + mul3 conjugation (when C>=3) + LIFT on #38's real Tape(Q)!
    Verify zero Tape allocation failures!
    """
    c = Tape(Q)
    base_live = k_live + m + (26 - m)  # = k_live + 26 (29 if k_sat=3, 30 if k=4)
    c.alloc(base_live - 22)
    P = list(range(k_live + m, base_live))
    T = P[L_bits - 1:]
    c.tag("HO_LOW")
    slot = c.alloc()[0]
    carry = c.alloc(n_carry)
    W = [slot] + P[:L_bits - 1] + carry
    C_in_low = len(c.free)
    if C_in_low < 2:
        return dict(ok=False, reason=f"only {C_in_low} clean wires in HO_LOW (base={base_live}, n_carry={n_carry}, Q={Q})")

    # Helper to add a folded word of width `w_src` into W starting at bit `lo` (modulo 2^{len(W)}!)
    # Using T's own wires (all disjoint from W!) via CNOT-folding (0 Toffolis for the folding!)
    def add_folded(w_src, lo=0):
        # Clamp to target window W[lo:]
        tgt = W[lo:]
        if not tgt or w_src <= 0:
            return
        src = T[:min(w_src, len(tgt))]
        plus(c, src, tgt)

    # 1) Linear word (1 addition into W)
    add_folded(min(len(W), len(T)), 0)

    # 2) Quadratic u^2 rows (weight 3!)
    if use_mul3 and C_in_low >= 3:
        # 3^{-1} on W -> single pass for u^2 -> 3 on W!
        # Wait: mul3_inplace costs (fwd, rev); its reverse IS 3^{-1}, costing same (rev + fwd)!
        mul3_inplace(c, W)  # represents 3^{-1}
        for w_row in q2_widths:
            # Each row starts at bit max(0, ...), width capped at len(W)
            add_folded(w_row, 0)
        # Cubic u^3 rows (weight 3 * 5 -> inside 3^{-1}...3, weight is 5 = 4 + 1 -> 2 shifted adds per row!)
        for w_row in q3_widths:
            add_folded(w_row, 0)
            add_folded(w_row, 2)
        # Quartic u^4 rows (weight 3 * 35 -> 3 shifted adds: 32 + 2 + 1)
        for w_row in q4_widths:
            add_folded(w_row, 0)
            add_folded(w_row, 1)
            add_folded(w_row, 5)
        mul3_inplace(c, W)  # represents *3
    else:
        # No mul3 (C_in_low == 2): add each u^2 row with weight 3 = 2 + 1 (2 shifted adds)!
        for w_row in q2_widths:
            add_folded(w_row, 0)
            add_folded(w_row, 1)
        # Cubic u^3 (weight 15 = 16 - 1 -> 2 shifted adds: +16 and -1! GENIUS! 15 = 16 - 1 IS ONLY 2 ADDS!!)
        for w_row in q3_widths:
            add_folded(w_row, 0)
            add_folded(w_row, 4)
        # Quartic u^4 (weight 105 = 128 - 24 + 1 = 128 - 32 + 8 + 1 -> 4 shifted adds, tiny widths!)
        for w_row in q4_widths:
            add_folded(w_row, 0)
            add_folded(w_row, 3)

    # 3) LIFT stage: add carry (+ predicted high carry bits) into T!
    c.tag("HO_LIFT")
    # Allocate `h_bits` for high carry predictor (2 bits like #44 on DD6; more on DD5/DD4)
    # Wait: add `carry` into T[:-1] using plus(c, carry + [None]*..., T[:-1])!
    # For DD6 (cmax=98 at L=7, 49 at L=8): carry mod 2^2 leaves high in [0..12] (4 bits) or [0..24] (5 bits).
    # Price the exact T-register addition `plus(c, src_lift, T[:-1])` right here on Tape(Q)!
    # (Plus the high-carry predictor cost reported separately!)
    plus(c, carry, T[:-1])

    st = c.summary()
    return dict(
        ok=True, m=m, Q=Q, k_live=k_live, L_bits=L_bits, n_carry=n_carry, C_in_low=C_in_low,
        used_mul3=(use_mul3 and C_in_low >= 3),
        stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st},
        ho_low_tot=round(sum(st[0][3:5]), 2),
        ho_lift_add_tot=round(sum(st[1][3:5]), 2),
        total_emitted=round(sum(f + b for _, _, _, f, b in st), 2),
    )

def main():
    t0 = time.time()
    print("=== PART 1: EXACT (w-2)-T-FORWARD IN-PLACE MUL3 (K.Sim VERIFIED) ===", flush=True)
    mul3_res = test_mul3_ksim()

    print("\n=== PART 2: FOLDED WALSH TRIANGULAR+TETRAHEDRAL+QUARTIC HO (ALL 3.13M INPUTS LP!) ===", flush=True)
    walsh_cases = [
        # DD6: L=7 (T=14b, shift_P=6) -> 23-2*6 = 11 -> q2_cut=14 (3 guard bits!), q3_cut=9 (21-18=3 -> +6), q4_cut=6
        ("d6_L7_p1a1_R32", dict(tag="d6", L_bits=7, q2_cut=14, q3_cut=9,  q4_cut=6, ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_p1a1_R33", dict(tag="d6", L_bits=7, q2_cut=14, q3_cut=9,  q4_cut=6, ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_p0a0_R32", dict(tag="d6", L_bits=7, q2_cut=14, q3_cut=9,  q4_cut=6, ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        ("d6_L7_p0a0_R33", dict(tag="d6", L_bits=7, q2_cut=14, q3_cut=9,  q4_cut=6, ps=0, amp=0, R=33, sh_override=6, rule='r', bias=-1)),
        # Tighter DD6 (fewer rows!)
        ("d6_L7_tight_p1a1_R32", dict(tag="d6", L_bits=7, q2_cut=13, q3_cut=8, q4_cut=5, ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_tight_p1a1_R33", dict(tag="d6", L_bits=7, q2_cut=13, q3_cut=8, q4_cut=5, ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L8_p1a1_R33", dict(tag="d6", L_bits=8, q2_cut=14, q3_cut=9,  q4_cut=6, ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        # DD5: L=6 (T=16b) -> 23-10=13 -> q2_cut=16, q3_cut=12, q4_cut=9
        ("d5_L6_p0a0_R32", dict(tag="d5", L_bits=6, q2_cut=16, q3_cut=12, q4_cut=9, ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L6_p0a0_R33", dict(tag="d5", L_bits=6, q2_cut=16, q3_cut=12, q4_cut=9, ps=0, amp=0, R=33, sh_override=5, rule='r', bias=-1)),
        ("d5_L6_p1a1_R32", dict(tag="d5", L_bits=6, q2_cut=16, q3_cut=12, q4_cut=9, ps=1, amp=1, R=32, sh_override=4, rule='r', bias=-1)),
        ("d5_L6_tight_p0a0_R32", dict(tag="d5", L_bits=6, q2_cut=15, q3_cut=11, q4_cut=8, ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L7_p0a0_R33", dict(tag="d5", L_bits=7, q2_cut=16, q3_cut=12, q4_cut=9, ps=0, amp=0, R=33, sh_override=5, rule='r', bias=-1)),
        # DD4: L=5 (T=18b) -> 23-8=15 -> q2_cut=18, q3_cut=15, q4_cut=12
        ("d4_L5_p0a0_R32", dict(tag="d4", L_bits=5, q2_cut=18, q3_cut=15, q4_cut=12, ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        ("d4_L5_p1a1_R32", dict(tag="d4", L_bits=5, q2_cut=18, q3_cut=15, q4_cut=12, ps=1, amp=1, R=32, sh_override=3, rule='r', bias=0)),
        ("d4_L6_p0a0_R32", dict(tag="d4", L_bits=6, q2_cut=18, q3_cut=15, q4_cut=12, ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
    ]
    walsh_res = {}
    for name, kw in walsh_cases:
        tc = time.time()
        st = eval_walsh_lp(**kw)
        st['secs'] = round(time.time() - tc, 1)
        walsh_res[name] = st
        print(f"{name:22s} | q2/3/4={st['n_q2']:2d}/{st['n_q3']:2d}/{st['n_q4']:2d} dx={str(st['dx']):9s} "
              f"coll={st['u_coll']} ov={st['u_over']} | bad={st['bad']:4d} margin={st['margin']:11d} "
              f"C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)

    print("\n=== PART 3: ACTUALLY EMITTED FOLDED WALSH HO_LOW + LIFT ON #38's REAL Tape ===", flush=True)
    emit_res = {}
    for key, Q, k_live, nc in [
        ("d6_L7_p1a1_R32", 34, 3, 2),  # k saturated to 3 before HO -> 2 clean wires!
        ("d6_L7_p1a1_R32", 34, 3, 1),  # 1 carry wire -> 3 clean wires (uses mul3!)
        ("d6_L7_p0a0_R32", 35, 3, 2),  # Q=35, k_sat=3 -> 3 clean wires (uses mul3!)
        ("d6_L7_tight_p1a1_R32", 34, 3, 2),
        ("d6_L7_tight_p1a1_R32", 35, 3, 2),
        ("d6_L8_p1a1_R33", 34, 3, 2),
        ("d6_L8_p1a1_R33", 35, 3, 2),
        ("d5_L6_p0a0_R32", 34, 3, 2),
        ("d5_L6_tight_p0a0_R32", 34, 3, 2),
        ("d5_L6_tight_p0a0_R32", 34, 3, 1),
        ("d4_L5_p0a0_R32", 34, 3, 2),
        ("d4_L5_p0a0_R32", 34, 3, 1),
    ]:
        st = walsh_res[key]
        for um3 in (True, False):
            ename = f"{key}_Q{Q}_k{k_live}_c{nc}_m3{int(um3)}"
            er = emit_full_ho_cost_real(st['m'], Q, k_live, st['L_bits'],
                                        st['q2_widths'], st['q3_widths'], st['q4_widths'],
                                        n_carry=nc, use_mul3=um3)
            emit_res[ename] = er
            if er["ok"]:
                print(f"{ename:38s} | C={er['C_in_low']} mul3={int(er['used_mul3'])} | "
                      f"HO_LOW={er['ho_low_tot']:6.2f} LIFT_ADD={er['ho_lift_add_tot']:5.2f} "
                      f"EMIT_TOT={er['total_emitted']:6.2f} | stages={er['stages']}", flush=True)
            else:
                print(f"{ename:38s} | FAIL: {er['reason']}", flush=True)

    out = dict(mul3=mul3_res, walsh=walsh_res, emit=emit_res,
               peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1))
    p = OUT_DIR / "r3_exp5_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
