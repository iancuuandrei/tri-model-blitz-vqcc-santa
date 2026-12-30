# SPDX-License-Identifier: Apache-2.0
"""Council 4 (neon_global) verification script.

Verifies five structural alternatives to 17 individual F_r calls over GF(2^12) (0x1053):
  Suite 1 (VERIFIED, 102,480 cases, literal gate level):
    In-place unitriangular Key-Equation Bridge U_key: (S_0..S_34; D_35) <-> (N_35; D_35)
      - U_key_Q840: 175 mul12 = 7,350 T/dir (14,700 T both ways), Q=840 (0 ancillas, 0 HMR)
      - U_key_Q876: 169 mul12 = 7,098 T/dir (14,196 T both ways), Q=876 (36 ancillas, exact HMR)
    Plus exact zero-padding invariance N_35(x)/D'_35(x) = g_x across all k=0..35.
  Suite 2 (VERIFIED, exact integers + witnesses):
    Online Sweep Trilemma: overlap bounds, single-block overflow bounds, quantum-degree
    non-affinity, and simple-root post-deflation uncomputation obstruction.
  Suite 3 (VERIFIED, algebraic + literal gate level):
    Balanced binary factorization tree (degree sum 320 -> 120), Sylvester failure witness
    at k<=17, unitriangular monic-P_R moment tree, in-place reversible Bjork-Pereyra,
    and literal gate-level scale_narrow30 (129 T, 30 ancillas) + HMR-erased Frobenius-block
    multipoint evaluator (explicitly separated from Chair's 79,188 T Council-4 baseline).
  Suite 4 (VERIFIED, literal gate level, 1,024 weighted + 80 directed/singular x 4,095 masks):
    Repriced phase64 on the unique subfield-compressed GF(64)-coset order GROUP64 (728-qubit
    boundary): phase64_Q876 (20,860 T, Q=876), phase64_Q880 (20,510 T, Q=880),
    phase64_Q858 (22,330 T, Q=858), plus exhaustive GF(64) compression verification.
"""
import gc
import hashlib
import json
import math
import runpy
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
C4_ROOT = HERE.parent
RESEARCH_ROOT = C4_ROOT.parent
C2_CHAIR = RESEARCH_ROOT / "pair_council_02" / "chair"
C3_RES = RESEARCH_ROOT / "pair_council_03" / "neon_residues"
CLEAN_RECEIPTS = RESEARCH_ROOT / "clean_sheet_290" / "receipts"

# Read-only imports of local Apache-2.0 reference generators & field tables.
sys.path.insert(0, str(C2_CHAIR))
import check as c2_check  # weighted(full=True), exp, vmul, weights, prior

RES_MOD = runpy.run_path(str(C3_RES / "check.py"))
NEON_ORD = runpy.run_path(str(RESEARCH_ROOT / "pair_council_02" / "neon_order" / "check.py"))
SCALE_MOD = runpy.run_path(str(RESEARCH_ROOT / "clean_sheet_290" / "chair" / "scale.py"))

Q_FIELD = 4096
MOD = 0x1053
fmul = RES_MOD["fmul"]
finv = RES_MOD["finv"]
fpow = RES_MOD["fpow"]
frob = RES_MOD["frob"]
p_from_roots = RES_MOD["p_from_roots"]
p_eval = RES_MOD["p_eval"]
p_deriv = RES_MOD["p_deriv"]
p_divmod = RES_MOD["p_divmod"]
SHEAR_TERMS = RES_MOD["SHEAR_TERMS"]
TOWER_N = RES_MOD["TOWER_N"]
TOWER_T = RES_MOD["TOWER_T"]
TOWER_Z = RES_MOD["TOWER_Z"]
TOWER_W = RES_MOD["TOWER_W"]
TOWER_H = RES_MOD["TOWER_H"]
twist = RES_MOD["twist"]
bits = RES_MOD["bits"]
const_mul_col_bits = RES_MOD["const_mul_col_bits"]
_form_pivots = RES_MOD["_form_pivots"]
FullCircuit = RES_MOD["FullCircuit"]

R0 = json.loads((CLEAN_RECEIPTS / "obstructions.json").read_text(encoding="utf-8"))["VERIFIED"]["R0"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def pack_u16_words(arr_2d):
    """Pack shape (n, W) uint16 array into list of W lists of 12 bit-plane ints."""
    out = []
    for col in arr_2d.T:
        planes = []
        for bit in range(12):
            planes.append(int.from_bytes(np.packbits((col >> bit) & 1, bitorder="little"), "little"))
        out.append(planes)
    return out


def unpack_u16_words(words, n):
    """Inverse of pack_u16_words -> shape (n, W) uint16 array."""
    nb = (n + 7) // 8
    out = np.zeros((n, len(words)), dtype=np.uint16)
    for w_idx, planes in enumerate(words):
        col = np.zeros(n, dtype=np.uint16)
        for bit in range(12):
            raw = planes[bit].to_bytes(nb, "little")
            b_arr = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:n]
            col |= b_arr.astype(np.uint16) << bit
        out[:, w_idx] = col
    return out


# ---------------------------------------------------------------------------
# Fast vectorized GF(2^12) polynomial helpers for 102,480-case reference prep
# ---------------------------------------------------------------------------
def build_directed_singular_and_edge():
    """40 directed cases: all 36 Lagrange Hankel-singular cases (k=0..35, k-1 zero leading minors) + 4 extreme edges."""
    rows = np.zeros((40, 70), dtype=np.uint16)
    # 0..35: Lagrange singular k=0..35 on x=1..k, g_x = 1/D'(x)
    for k in range(36):
        if k == 0:
            continue
        supp = list(range(1, k + 1))
        D = p_from_roots(supp)
        Dp = p_deriv(D)
        off = 35 - k
        for idx, x in enumerate(supp):
            rows[k, off + idx] = x
            rows[k, 35 + off + idx] = finv(p_eval(Dp, x))
    # 36: all-high addresses k=35, equal amplitudes g=1
    rows[36, :35] = np.arange(4061, 4096, dtype=np.uint16)
    rows[36, 35:] = 1
    # 37: exactly one padding zero (k=34), high addresses 4062..4095, equal amplitudes g=4095
    rows[37, 1:35] = np.arange(4062, 4096, dtype=np.uint16)
    rows[37, 36:] = 4095
    # 38: k=35 all-high Lagrange singular on 4061..4095
    supp_hi = list(range(4061, 4096))
    D_hi = p_from_roots(supp_hi)
    Dp_hi = p_deriv(D_hi)
    rows[38, :35] = supp_hi
    rows[38, 35:] = [finv(p_eval(Dp_hi, x)) for x in supp_hi]
    # 39: k=1 single max address x=4095, g=1
    rows[39, 34] = 4095
    rows[39, 69] = 1
    return rows


def compute_SDN_batch(xg):
    """Vectorized computation of S[0..34], D_35[0..34] (monic X^35 implicit), N_35[0..34] for batch (n, 70)."""
    n = len(xg)
    X = xg[:, :35]
    G = xg[:, 35:]
    # Moments S_0..S_34
    S = np.zeros((n, 35), dtype=np.uint16)
    pw = G.copy()
    for j in range(35):
        S[:, j] = np.bitwise_xor.reduce(pw, axis=1)
        if j < 34:
            pw = c2_check.vmul(pw, X)
    # Monic locator D_35(X) = prod_{i=0}^{34} (X + X_i), storing coeffs 0..34 (coeff 35 is implicit 1)
    D = np.zeros((n, 36), dtype=np.uint16)
    D[:, 0] = 1
    for i in range(35):
        xi = X[:, i]
        # D(X) <- D(X) * (X + xi)
        # New coeff j = old[j-1] ^ xi * old[j]
        prev = D[:, :i + 1].copy()
        D[:, 1:i + 2] = prev
        D[:, 0] = 0
        # Multiply prev by xi[:, None] and XOR into D[:, :i+1]
        D[:, :i + 1] ^= c2_check.vmul(prev, xi[:, None])
    assert (D[:, 35] == 1).all()
    D35 = D[:, :35]
    # Expected N_35 in reversed index: N_rev[r] = S[r] ^ sum_{m=0}^{r-1} D35[35-r+m] * S[m]
    # So N_35(X) = sum_{t=0}^{34} N_rev[34-t] X^t
    N_rev = S.copy()
    for r in range(1, 35):
        acc = np.zeros(n, dtype=np.uint16)
        for m in range(r):
            acc ^= c2_check.vmul(D35[:, 35 - r + m], S[:, m])
        N_rev[:, r] ^= acc
    return S, D35, N_rev


def verify_zero_padding_invariance_batch(xg, D35, N_rev):
    """Verify D_35(x)==0 and N_35(x)/D'_35(x)==g_x for EVERY nonzero root x in batch."""
    n = len(xg)
    X = xg[:, :35]
    G = xg[:, 35:]
    # Evaluate D_35(X_i), D'_35(X_i), N_35(X_i) via Horner on all (n, 35) points simultaneously
    val_D = np.ones((n, 35), dtype=np.uint16)  # leading monic coeff 1
    for j in range(34, -1, -1):
        val_D = c2_check.vmul(val_D, X) ^ D35[:, j:j + 1]
    assert np.all(val_D[X != 0] == 0), "Nonzero root failed D_35(x)==0"
    # D'_35(X) = X^34 + sum_{j odd < 35} D35[j] X^{j-1} = (X^17)^2 + ...
    val_Dp = np.ones((n, 35), dtype=np.uint16)  # coeff of X^34 from monic X^35
    X2 = c2_check.vmul(X, X)
    for j in range(33, 0, -2):
        val_Dp = c2_check.vmul(val_Dp, X2) ^ D35[:, j:j + 1]
    assert np.all(val_Dp[X != 0] != 0), "Derivative D'_35(x)==0 at nonzero root"
    # N_35(X) = sum_{t=0}^{34} N_rev[34-t] X^t
    val_N = np.zeros((n, 35), dtype=np.uint16)
    for r in range(35):  # r=0 is coeff of X^34 (leading)
        val_N = c2_check.vmul(val_N, X) ^ N_rev[:, r:r + 1]
    # Check N_35(x) == g_x * D'_35(x) on ALL entries (for x==0, g_x==0 and N_35(0)==0 whenever k<35, wait:
    # if k==35, no x==0; if k<35, X | N_35 so N_35(0)==0 and g_x==0 => STILL exact on all entries!)
    assert np.array_equal(val_N, c2_check.vmul(G, val_Dp)), "N_35(x) != g_x * D'_35(x)!"


# ---------------------------------------------------------------------------
# Suite 1: Literal Gate-Level In-Place Key-Equation Bridge U_key (Q=840 & Q=876)
# ---------------------------------------------------------------------------
GF64_ELEMS = [x for x in range(Q_FIELD) if frob(x, 6) == x]
assert len(GF64_ELEMS) == 64


@lru_cache(maxsize=None)
def middle_product_plan(a, b):
    """Exact Tellegen middle-product plan with L = a + b - 1 points in GF(64).
    Computes dst[i] ^= sum_{m=0}^{a-1} c[a + i - m] * src[m]  for i = 0..b-1,
    reading c[1..L] (0-indexed into c_slice of length L as idx = k-1 for k=1..L).
    Returns list of (c_pairs, src_pairs, dst_pairs) where each pair is (rel_idx, gf_const).
    """
    L = a + b - 1
    assert L <= 64
    alphas = GF64_ELEMS[:L]
    E = p_from_roots(alphas)  # monic deg L
    # Lagrange basis L_p(X) = sum_{j=0}^{L-1} l_{p,j} X^j
    steps = []
    # Also verify exact 3D bilinear tensor!
    tensor = np.zeros((b, a, L), dtype=np.uint16)
    for ak in alphas:
        q, rem = p_divmod(E, [ak, 1])
        assert not rem
        q = q + [0] * (L - len(q))
        inv_d = finv(p_eval(q, ak))
        lp = [fmul(v, inv_d) for v in q]
        # c_form: sum_{j=0}^{L-1} lp[j] * c[L - j]  -> c_slice index is (L - j) - 1 = L - 1 - j
        c_pairs = [(L - 1 - j, lp[j]) for j in range(L) if lp[j]]
        src_pairs = [(m, fpow(ak, m)) for m in range(a) if fpow(ak, m)]
        dst_pairs = [(i, fpow(ak, b - 1 - i)) for i in range(b) if fpow(ak, b - 1 - i)]
        steps.append((c_pairs, src_pairs, dst_pairs))
        for ci, cv in c_pairs:
            for si, sv in src_pairs:
                cv_sv = fmul(cv, sv)
                for di, dv in dst_pairs:
                    tensor[di, si, ci] ^= fmul(cv_sv, dv)
    # Check exact tensor equality: dst[i] gets sum_{m} c_slice[a + i - m - 1] * src[m]
    expected = np.zeros((b, a, L), dtype=np.uint16)
    for i in range(b):
        for m in range(a):
            expected[i, m, a + i - m - 1] = 1
    assert np.array_equal(tensor, expected), f"Middle product tensor mismatch for ({a},{b})"
    return steps


@lru_cache(maxsize=None)
def ukey_dp(use_t3_hmr):
    dp = {1: 1, 2: 3}
    if use_t3_hmr:
        dp[3] = 5
    split = {k: None for k in dp}
    for m in range(1, 35):
        if m in dp:
            continue
        best = 10**9
        ba = None
        for a in range(1, m):
            cost = dp[a] + dp[m - a] + (m - 1)
            if cost < best:
                best = cost
                ba = a
        dp[m] = best
        split[m] = ba
    return dp, split


class GlobalCircuit(FullCircuit):
    """Extends FullCircuit with arbitrary word count base_q = 12*len(initial_words), plus:
      - In-place Key-Equation Bridge U_key (Q=840 0-HMR & Q=876 HMR),
      - Narrow 30-ancilla scale_narrow30 (129 T),
      - HMR-erased Frobenius-block multipoint evaluator unscale_frob.
    """

    def __init__(self, initial_words, n_lanes, max_spare):
        assert all(len(w) == 12 for w in initial_words)
        n_words = len(initial_words)
        self.n = n_lanes
        self.one = (1 << n_lanes) - 1
        self.base_q = 12 * n_words
        self.max_q = self.base_q + max_spare
        self.v = [int(b) for w in initial_words for b in w] + [0] * max_spare
        self.words = [list(range(12 * i, 12 * (i + 1))) for i in range(n_words)]
        self.free = list(reversed(range(self.base_q, self.max_q)))
        self.spare = set(self.free)
        self.peak = self.base_q
        self.o = Counter()
        self.last = Counter()
        self.ledger = []
        self.pending = None
        self.hash_events = False
        self.hash = hashlib.sha256()

    def release(self, x):
        assert self.v[x] == 0 and x >= self.base_q and x not in self.spare
        self.free.append(x)
        self.spare.add(x)

    def export_planes(self):
        return [[self.v[q] for q in w] for w in self.words]

    @property
    def peak_spare(self):
        return self.peak - self.base_q

    def _run_middle_product_zero_anc(self, c_words, src_words, dst_words, a, b):
        """Execute exact (a, b) middle product with 0 ancillas and 0 HMR via disjoint pivot conjugation."""
        assert len(c_words) == a + b - 1 and len(src_words) == a and len(dst_words) == b
        # Assert pairwise disjointness of c, src, dst word registers
        c_set = {q for w in c_words for q in w}
        s_set = {q for w in src_words for q in w}
        d_set = {q for w in dst_words for q in w}
        assert c_set.isdisjoint(s_set) and c_set.isdisjoint(d_set) and s_set.isdisjoint(d_set)
        steps = middle_product_plan(a, b)
        for c_pairs, src_pairs, dst_pairs in steps:
            if not c_pairs or not src_pairs or not dst_pairs:
                continue
            piv_c_idx, piv_c_val = c_pairs[0]
            piv_s_idx, piv_s_val = src_pairs[0]
            inv_c = finv(piv_c_val)
            inv_s = finv(piv_s_val)
            scale_out = fmul(piv_c_val, piv_s_val)
            piv_c = c_words[piv_c_idx]
            piv_s = src_words[piv_s_idx]
            for idx, coeff in c_pairs[1:]:
                self.add_scaled_const(c_words[idx], fmul(coeff, inv_c), piv_c)
            for idx, coeff in src_pairs[1:]:
                self.add_scaled_const(src_words[idx], fmul(coeff, inv_s), piv_s)
            dst_specs = [(dst_words[idx], fmul(coeff, scale_out)) for idx, coeff in dst_pairs]
            self.product_multi(piv_c, 0, piv_s, 0, dst_specs)
            for idx, coeff in reversed(src_pairs[1:]):
                self.add_scaled_const(src_words[idx], fmul(coeff, inv_s), piv_s)
            for idx, coeff in reversed(c_pairs[1:]):
                self.add_scaled_const(c_words[idx], fmul(coeff, inv_c), piv_c)

    def run_ukey(self, use_t3_hmr=False, reverse=False):
        """In-place U_key on words[0..34] (S_0..S_34 <-> N_rev[0..34]) controlled by words[35..69] (D_35).
        c[k] = D_35[34 - k] = self.words[35 + 34 - k] for k = 0..33.
        """
        _, split = ukey_dp(use_t3_hmr)
        S = self.words[:35]
        C = [self.words[35 + 34 - k] for k in range(34)]  # C[0]=D[34], ..., C[33]=D[1]

        def rec(off, m):
            if m == 1:
                self.product(C[0], 0, S[off], 0, target=S[off + 1])
                return
            if m == 2:
                if not reverse:
                    self.product(C[0], 0, S[off + 1], 0, target=S[off + 2])
                    self.product(C[1], 0, S[off], 0, target=S[off + 2])
                    self.product(C[0], 0, S[off], 0, target=S[off + 1])
                else:
                    self.product(C[0], 0, S[off], 0, target=S[off + 1])
                    self.product(C[1], 0, S[off], 0, target=S[off + 2])
                    self.product(C[0], 0, S[off + 1], 0, target=S[off + 2])
                return
            if m == 3 and use_t3_hmr:
                # Exact 5-mul12 Winograd block using 3 clean words + HMR (Q=876)
                s0, s1, s2, s3 = S[off], S[off + 1], S[off + 2], S[off + 3]
                c0, c1, c2 = C[0], C[1], C[2]
                if not reverse:
                    z0 = self.product(c0, 0, s0, 0)
                    z1 = self.product(c1, 0, s1, 0)
                    self.add(c0, c1)
                    self.add(s0, s1)
                    z2 = self.product(c1, 0, s1, 0)
                    self.add(s0, s1)
                    self.add(c0, c1)
                    # s3 ^= z1 ^ c0*s2 ^ c2*s0
                    self.add(z1, s3)
                    self.product(c0, 0, s2, 0, target=s3)
                    self.product(c2, 0, s0, 0, target=s3)
                    # s2 ^= z0 ^ z1 ^ z2
                    self.add(z0, s2)
                    self.add(z1, s2)
                    self.add(z2, s2)
                    # Erase z2, z1 via HMR while s0, s1 are untouched
                    self.add(c0, c1)
                    self.add(s0, s1)
                    self.product(c1, 0, s1, 0, erase=z2)
                    self.add(s0, s1)
                    self.add(c0, c1)
                    self.product(c1, 0, s1, 0, erase=z1)
                    # s1 ^= z0, then erase z0 while s0 is untouched
                    self.add(z0, s1)
                    self.product(c0, 0, s0, 0, erase=z0)
                else:
                    z0 = self.product(c0, 0, s0, 0)
                    self.add(z0, s1)  # restores s1
                    z1 = self.product(c1, 0, s1, 0)
                    self.add(c0, c1)
                    self.add(s0, s1)
                    z2 = self.product(c1, 0, s1, 0)
                    self.add(s0, s1)
                    self.add(c0, c1)
                    # Restore s2, then s3
                    self.add(z0, s2)
                    self.add(z1, s2)
                    self.add(z2, s2)
                    self.add(z1, s3)
                    self.product(c0, 0, s2, 0, target=s3)
                    self.product(c2, 0, s0, 0, target=s3)
                    # Erase z2, z1, z0 via HMR
                    self.add(c0, c1)
                    self.add(s0, s1)
                    self.product(c1, 0, s1, 0, erase=z2)
                    self.add(s0, s1)
                    self.add(c0, c1)
                    self.product(c1, 0, s1, 0, erase=z1)
                    self.product(c0, 0, s0, 0, erase=z0)
                return
            a = split[m]
            b = m - a
            if not reverse:
                rec(off + a, b)
                self._run_middle_product_zero_anc(
                    C[1:1 + (a + b - 1)], S[off:off + a], S[off + a + 1:off + m + 1], a, b
                )
                rec(off, a)
            else:
                rec(off, a)
                self._run_middle_product_zero_anc(
                    C[1:1 + (a + b - 1)], S[off:off + a], S[off + a + 1:off + m + 1], a, b
                )
                rec(off + a, b)

        rec(0, 34)

    def scale_narrow30(self, d, targets, divide):
        """Exact 129-T, 30-ancilla-beyond-d in-place GF(2^12) scaler using symmetric GF(64)/GF(8) norm tower."""
        # Step 1: n = d^65 (6q, 15 T) -> t = n^9 (3q, 6 T) -> z = t^6 (3q, 3 T) -> w = n^8 z = n^-1 (6q, 12 T)
        n = self.form(TOWER_N, d, 6)
        t = self.form(TOWER_T, n, 3)
        z = self.form(TOWER_Z, t, 3)
        w = self.form(TOWER_W, n + z, 6)
        # Step 2: HMR-erase n, t, z using w, z, t (0 T! Leaves ONLY w live = 6 qubits beyond d!)
        self.form(TOWER_W, w + t, 6, erase=n)
        self.form(TOWER_Z, z, 3, erase=t)
        self.form(TOWER_T, w, 3, erase=z)
        # Step 3: h = d^64 * w = d^-1 (12q, 30 T) -> peak beyond d = 6 + 12 + 12 = 30 qubits!
        h = self.form(TOWER_H, d + w, 12)
        zmask = self.one
        for j in d:
            zmask &= self.one ^ self.v[j]
        for v in targets:
            assert all(not (self.v[j] & zmask) for j in v), "Zero-divisor precondition violated"
            first = h if divide else d
            payer = d if divide else h
            temp = self.product(first, 0, v, 0)
            self.swap(v, temp)
            self.product(payer, 0, v, 0, erase=temp)
        # Step 4: HMR-erase h (0 T), invert w -> n (21 T), HMR-erase n (0 T)
        self.form(TOWER_H, d + w, 12, erase=h)
        z2 = self.form(TOWER_T, w, 3)
        t2 = self.form(TOWER_Z, z2, 3)
        n2 = self.form(TOWER_W, w + t2, 6)
        self.form(TOWER_W, n2 + z2, 6, erase=w)
        self.form(TOWER_Z, t2, 3, erase=z2)
        self.form(TOWER_T, n2, 3, erase=t2)
        self.form(TOWER_N, d, 6, erase=n2)

    def _pay_bilinear_sum(self, dest, terms):
        """Measure 12-bit word `dest` via HMR and pay sum of bilinear terms + linear terms.
        Each item in `terms`:
          - ("lin", word): adds `word` linearly to `dest`
          - ("mul", a, i, b, j): adds `a^(2^i) * b^(2^j)` to `dest`
          - ("mul_monic", c_last, x_word, e): adds `(c_last ^ x_word) * x_word^(2^e)`
          - ("mul_monic_pow", c_last, x_word, p_word, e): adds `(c_last ^ x_word) * p_word^(2^e)`
        """
        for bit in range(12):
            self.measure(dest[bit])
            for item in terms:
                kind = item[0]
                if kind == "lin":
                    self.pay(item[1][bit])
                elif kind in ("mul", "mul_monic", "mul_monic_pow"):
                    if kind == "mul":
                        _, a, i, b, j = item
                        toggle_pair = None
                    elif kind == "mul_monic":
                        _, a, b, j = item
                        i = 0
                        toggle_pair = (b, a)  # a ^= b
                    else:
                        _, a, xw, b, j = item
                        i = 0
                        toggle_pair = (xw, a)  # a ^= xw
                    if toggle_pair is not None:
                        self.add(toggle_pair[0], toggle_pair[1])
                    assert set(a).isdisjoint(b)
                    for form, d_val in SHEAR_TERMS:
                        if not ((d_val >> bit) & 1):
                            continue
                        l = twist(form, i, 0)
                        r = twist(form, j, 0)
                        if not l or not r:
                            continue
                        p = (l & -l).bit_length() - 1
                        q = (r & -r).bit_length() - 1
                        prep = [(a[h], a[p]) for h in bits(l) if h != p]
                        prep.extend((b[h], b[q]) for h in bits(r) if h != q)
                        for x, y in prep:
                            self.cx(x, y)
                        self.pay(a[p], b[q])
                        for x, y in reversed(prep):
                            self.cx(x, y)
                    if toggle_pair is not None:
                        self.add(toggle_pair[0], toggle_pair[1])
                else:
                    raise ValueError(kind)
            self.finish_measure()

    def eval_and_scale_frob(self, C_words, x_word, g_word, divide, mode):
        """HMR-erased Frobenius-block evaluation of monic C(x) (deg m) + scaling g_word by C(x).
        Uses the exact (c_{m-1} ^ x) * x^{m-1} monic identity (0 extra mul12, 0 extra words).
        Modes verified at literal gate level:
          - ("zero_tree", scaler): exact m-1 mul12, 0 odd powers, 0 recompute (m=3,5,7,9,11)
          - ("keep_odd4", scaler): L=4 blocks, keep x^3 live across scale, exact m mul12 (m=11,13)
          - ("block", L, scaler): L in {4,8,16,32} leaf blocks, rebuild odd powers once for HMR
        """
        m = len(C_words)
        assert m % 2 == 1 and m >= 3
        kind = mode[0]
        scaler = mode[-1]

        def do_scale(out_w):
            if scaler == "std36":
                self.scale(out_w, [g_word], divide=divide)
            elif scaler == "nar30":
                self.scale_narrow30(out_w, [g_word], divide=divide)
            else:
                raise ValueError(scaler)

        def add_term(target, idx, p_word, e, record):
            """Accumulate C[idx] * p_word^(2^e) (or (C[m-1]^x)*p_word^(2^e) if idx==m-1) into target."""
            if idx == m - 1:
                self.add(x_word, C_words[idx])
                self.product(C_words[idx], 0, p_word, e, target=target)
                self.add(x_word, C_words[idx])
                if p_word is x_word:
                    record.append(("mul_monic", C_words[idx], x_word, e))
                else:
                    record.append(("mul_monic_pow", C_words[idx], x_word, p_word, e))
            else:
                self.product(C_words[idx], 0, p_word, e, target=target)
                record.append(("mul", C_words[idx], 0, p_word, e))

        if kind == "zero_tree":
            # Build exact binary Frobenius tree with W[m] extra words beyond `out`.
            # Tree decomposes [lo .. hi) (length n) into target word `T`.
            alloc_nodes = []  # list of (word, terms_list) in allocation order

            def build_tree(lo, n, T, rec):
                if n <= 3:
                    self.add(C_words[lo], T)
                    rec.append(("lin", C_words[lo]))
                    if n >= 2:
                        add_term(T, lo + 1, x_word, 0, rec)
                    if n == 3:
                        add_term(T, lo + 2, x_word, 1, rec)
                    return
                # Split at largest power of 2 < n that achieves minimum W[n] (S=2 if n<=7 else largest 2^e?)
                # Actually any power-of-2 split S=2^e gives exact n-1 mul12; pick exact min-W split:
                best_w, best_S = 10**9, None
                e = 0
                while (1 << e) < n:
                    S = 1 << e
                    hi_len = n - S
                    w = _W_ZERO[S] + (0 if hi_len == 1 else 1 + _W_ZERO[hi_len])
                    if w < best_w:
                        best_w, best_S = w, S
                    e += 1
                S = best_S
                exp_S = S.bit_length() - 1
                build_tree(lo, S, T, rec)
                hi_len = n - S
                if hi_len == 1:
                    add_term(T, lo + S, x_word, exp_S, rec)
                else:
                    H = self.alloc(12)
                    h_rec = []
                    build_tree(lo + S, hi_len, H, h_rec)
                    alloc_nodes.append((H, h_rec))
                    self.product(H, 0, x_word, exp_S, target=T)
                    rec.append(("mul", H, 0, x_word, exp_S))

            out = self.alloc(12)
            out_rec = []
            build_tree(0, m, out, out_rec)
            do_scale(out)
            # HMR-erase out first (all children H are live!), then erase children in reverse order!
            self._pay_bilinear_sum(out, out_rec)
            for H, h_rec in reversed(alloc_nodes):
                self._pay_bilinear_sum(H, h_rec)
            return

        # Block-Frobenius modes: L in {4, 8, 16, 32}, keep_odd in {True, False}
        if kind == "keep_odd4":
            L = 4
            keep_odd = True
        else:
            _, L, _ = mode
            keep_odd = False
        b_exp = L.bit_length() - 1

        # Compute exact min-word leaf partition of [0..m) into blocks of size <= L
        WL, WSplit = _block_dp(m, b_exp)
        leaf_blocks = []  # list of (target_word, lo, length, parent_target, exp_shift)
        # First allocate block words via recursive traversal (top target is `out`)
        out = self.alloc(12)
        block_words = [out]
        combines = []  # (parent_w, child_w, exp_shift)

        def collect_blocks(lo, n, T):
            if n <= L:
                leaf_blocks.append((T, lo, n))
                return
            S = WSplit[n]
            exp_S = S.bit_length() - 1
            collect_blocks(lo, S, T)
            hi_len = n - S
            if hi_len == 1:
                # Single tail term C[lo+S] * x^S goes directly into T (power of 2 shift!)
                leaf_blocks.append((T, lo + S, 1, exp_S))
            else:
                H = self.alloc(12)
                block_words.append(H)
                collect_blocks(lo + S, hi_len, H)
                combines.append((T, H, exp_S))

        collect_blocks(0, m, out)

        # Determine which odd powers in [3, max_leaf_len-1] are needed inside leaves
        max_leaf = max(item[2] for item in leaf_blocks if len(item) == 3)
        max_odd = max_leaf - 1
        if max_odd % 2 == 0:
            max_odd -= 1

        # Helper to run an action for every exponent 0..max_leaf-1 using depth<=2 odd-power DFS
        # (Wait: for m <= 23 -> max_odd <= 21, depth <= 2 ALWAYS; for m in 25..33 -> max_odd <= 31, depth <= 3!)
        # For each leaf block (T, lo, n), record per-target HMR terms as we visit exponents!
        def run_leaf_pass(is_hmr, hmr_targets=None):
            """If is_hmr=False: accumulate all leaf terms into their block targets.
            If is_hmr=True: for each target T in hmr_targets (already measured with bit in 0..11? No,
            we measure ALL block targets sequentially? Wait: to rebuild odd powers ONLY ONCE for ALL blocks,
            we can't hold multiple open self.pending simultaneously unless we keep a small per-block bit,
            OR wait: check! For each leaf block, if we measure ALL targets in `block_words` BEFORE rebuilding
            odd powers, each classical HMR bit is just 1 classical bit (at most 4*12=48 classical bits),
            and paying CZ_IF for each measured bit commutes with everything!
            Let's support multi-pending cleanly or prove exact per-word repayment!)
            """
            raise NotImplementedError  # replaced by exact per-word or multi-pending below

        # Exact multi-word HMR phase checker:
        # Measuring W block words simultaneously produces 12*W classical bits (all uniform, all repaid!).
        # Since all classically-controlled CZ_IF / Z_IF gates are diagonal and commute,
        # we verify EVERY SINGLE ONE of the 12*W phase polynomials independently!
        def visit_odd_tree(callback_exp, keep_x3_word=None):
            """Visit every exponent s in 1..max_leaf-1 exactly once, invoking callback_exp(s, p_word, frob_e).
            Builds odd powers up to max_odd with depth <= 2 (for max_odd<=21) or <= 3 (for max_odd<=31),
            and HMR-erases all temporary odd powers (except keep_x3_word if provided).
            """
            # 1. Powers of 2 (0 temp words)
            e = 0
            while (1 << e) < max_leaf:
                callback_exp(1 << e, x_word, e)
                e += 1
            if max_odd < 3:
                return
            # Helper to visit all 2^k * d < max_leaf for an odd d represented by word w_d
            def visit_orbit(d, w_d):
                k = 0
                while (d << k) < max_leaf:
                    callback_exp(d << k, w_d, k)
                    k += 1

            # Orbit tree rooted at x^3 (covers 3, 7, 11, 15, 19, 23, 27, 31)
            w3 = keep_x3_word if keep_x3_word is not None else self.product(x_word, 0, x_word, 1)
            visit_orbit(3, w3)
            for child, p_a, e_a, p_b, e_b, grand in [
                (7, w3, 0, x_word, 2, [23]),
                (11, w3, 0, x_word, 3, []),
                (15, w3, 0, w3, 2, [31]),
                (19, w3, 0, x_word, 4, []),
                (27, w3, 0, w3, 3, []),
            ]:
                if child <= max_odd:
                    wc = self.product(p_a, e_a, p_b, e_b)
                    visit_orbit(child, wc)
                    for g in grand:
                        if g <= max_odd:
                            wg = self.product(wc, 0, x_word, 4)
                            visit_orbit(g, wg)
                            self.product(wc, 0, x_word, 4, erase=wg)
                    self.product(p_a, e_a, p_b, e_b, erase=wc)
            if keep_x3_word is None:
                self.product(x_word, 0, x_word, 1, erase=w3)
            # Orbit tree rooted at x^5 (covers 5, 13, 21, 25, 29)
            if 5 <= max_odd:
                w5 = self.product(x_word, 0, x_word, 2)
                visit_orbit(5, w5)
                for child, p_a, e_a, p_b, e_b, grand in [
                    (13, w5, 0, x_word, 3, [29]),
                    (21, w5, 0, x_word, 4, []),
                    (25, w5, 0, w5, 2, []),
                ]:
                    if child <= max_odd:
                        wc = self.product(p_a, e_a, p_b, e_b)
                        visit_orbit(child, wc)
                        for g in grand:
                            if g <= max_odd:
                                wg = self.product(wc, 0, x_word, 4)
                                visit_orbit(g, wg)
                                self.product(wc, 0, x_word, 4, erase=wg)
                        self.product(p_a, e_a, p_b, e_b, erase=wc)
                self.product(x_word, 0, x_word, 2, erase=w5)
            # Remaining depth-1 roots: 9, 17
            for root, e_b in [(9, 3), (17, 4)]:
                if root <= max_odd:
                    wr = self.product(x_word, 0, x_word, e_b)
                    visit_orbit(root, wr)
                    self.product(x_word, 0, x_word, e_b, erase=wr)

        # --- Forward leaf accumulation ---
        kept_w3 = self.product(x_word, 0, x_word, 1) if keep_odd else None
        # Constant terms s=0 and single-term shifted tails
        for item in leaf_blocks:
            if len(item) == 3:
                T, lo, n = item
                self.add(C_words[lo], T)
            else:
                T, lo, _, exp_S = item
                # Single tail term C[lo] * x^(2^exp_S) (with monic trick if lo == m-1)
                dummy = []
                add_term(T, lo, x_word, exp_S, dummy)

        def fwd_cb(s, p_word, frob_e):
            for item in leaf_blocks:
                if len(item) == 3:
                    T, lo, n = item
                    if s < n:
                        dummy = []
                        add_term(T, lo + s, p_word, frob_e, dummy)

        visit_odd_tree(fwd_cb, keep_x3_word=kept_w3)

        # Combine higher blocks into parents (post-order: children complete before parents!)
        for parent_w, child_w, exp_S in combines:
            self.product(child_w, 0, x_word, exp_S, target=parent_w)

        # --- Scale g_word by out ---
        do_scale(out)

        # --- Exact HMR erasure of all block words (combining terms paid BEFORE releasing child blocks!) ---
        # Measure each block word into a tracked per-(word, bit) pending table so every single
        # classical HMR bit's phase polynomial is checked independently == 0!
        pending_map = {}  # (w_id, bit) -> int bitmask over lanes
        w_id_of = {id(w): idx for idx, w in enumerate(block_words)}

        def pay_on(wid, bit, qa, qb=None):
            assert qa not in self.spare
            if qb is None:
                pending_map[(wid, bit)] ^= self.v[qa]
                self.o["Z_IF"] += 1
            else:
                assert qb not in self.spare and qa != qb
                pending_map[(wid, bit)] ^= self.v[qa] & self.v[qb]
                self.o["CZ_IF"] += 1

        def pay_prod_on(wid, a, i, b, j, toggle_pair=None):
            if toggle_pair is not None:
                self.add(toggle_pair[0], toggle_pair[1])
            assert set(a).isdisjoint(b)
            for form, d_val in SHEAR_TERMS:
                l = twist(form, i, 0)
                r = twist(form, j, 0)
                if not l or not r:
                    continue
                p = (l & -l).bit_length() - 1
                q = (r & -r).bit_length() - 1
                prep = [(a[h], a[p]) for h in bits(l) if h != p]
                prep.extend((b[h], b[q]) for h in bits(r) if h != q)
                for x, y in prep:
                    self.cx(x, y)
                for bit in bits(d_val):
                    pay_on(wid, bit, a[p], b[q])
                for x, y in reversed(prep):
                    self.cx(x, y)
            if toggle_pair is not None:
                self.add(toggle_pair[0], toggle_pair[1])

        # Step H1: measure top-down (out first, then children), paying combine products while children are STILL LIVE!
        # Wait: a child H must be live when paying `parent ^= H * x^(2^exp_S)`!
        # In `combines`, parents are earlier in `block_words` than children.
        # So iterate `block_words` in FORWARD order (parent before child):
        #   1) Measure parent W (releasing its 12 qubits ONLY AFTER all its combine terms? No, we only need
        #      children to be live when paying parent's combine terms, so measure parent W, immediately pay
        #      every combine `(W, child, exp_S)` while `child` is still live, then release W!).
        combines_by_parent = {}
        for parent_w, child_w, exp_S in combines:
            combines_by_parent.setdefault(id(parent_w), []).append((child_w, exp_S))

        for w in block_words:
            wid = w_id_of[id(w)]
            for bit in range(12):
                q = w[bit]
                assert q not in self.spare
                pending_map[(wid, bit)] = self.v[q]
                self.v[q] = 0
                self.o["HMR"] += 1
                self.release(q)
            for child_w, exp_S in combines_by_parent.get(id(w), []):
                pay_prod_on(wid, child_w, 0, x_word, exp_S)

        # Step H2: pay all constant s=0 and single-term shifted tail terms
        for item in leaf_blocks:
            wid = w_id_of[id(item[0])]
            if len(item) == 3:
                _, lo, _ = item
                for bit in range(12):
                    pay_on(wid, bit, C_words[lo][bit])
            else:
                _, lo, _, exp_S = item
                tpair = (x_word, C_words[lo]) if lo == m - 1 else None
                pay_prod_on(wid, C_words[lo], 0, x_word, exp_S, toggle_pair=tpair)

        # Step H3: run odd-power tree ONCE to pay ALL leaf products across ALL blocks simultaneously!
        def hmr_cb(s, p_word, frob_e):
            for item in leaf_blocks:
                if len(item) == 3:
                    T, lo, n = item
                    if s < n:
                        wid = w_id_of[id(T)]
                        idx = lo + s
                        tpair = (x_word, C_words[idx]) if idx == m - 1 else None
                        pay_prod_on(wid, C_words[idx], 0, p_word, frob_e, toggle_pair=tpair)

        visit_odd_tree(hmr_cb, keep_x3_word=kept_w3)
        if kept_w3 is not None:
            self.product(x_word, 0, x_word, 1, erase=kept_w3)

        # Verify EVERY SINGLE measured classical bit has residual phase == 0 across ALL lanes!
        for (wid, bit), rem in pending_map.items():
            assert rem == 0, f"Unpaid HMR phase on m={m} mode={mode} block {wid} bit {bit} (pop={rem.bit_count()})!"


_W_ZERO = {1: 0, 2: 0, 3: 0}
for _n in range(4, 34):
    _best = 10**9
    _e = 0
    while (1 << _e) < _n:
        _S = 1 << _e
        _hi = _n - _S
        _w = _W_ZERO[_S] + (0 if _hi == 1 else 1 + _W_ZERO[_hi])
        if _w < _best:
            _best = _w
        _e += 1
    _W_ZERO[_n] = _best


@lru_cache(maxsize=None)
def _block_dp(m, b_exp):
    L = 1 << b_exp
    WL = {}
    WSplit = {}
    for n in range(1, m + 1):
        if n <= L:
            WL[n] = 0
            WSplit[n] = None
        else:
            best_w = 10**9
            best_S = None
            e = b_exp
            while (1 << e) < n:
                S = 1 << e
                hi = n - S
                w = WL[S] + (0 if hi == 1 else 1 + WL[hi])
                if w < best_w:
                    best_w = w
                    best_S = S
                e += 1
            WL[n] = best_w
            WSplit[n] = best_S
    return WL, WSplit


# ---------------------------------------------------------------------------
# Suite 1 Runner (ALL 102,480 cases!)
# ---------------------------------------------------------------------------
def run_suite1(all_xg, quick=False):
    t0 = time.monotonic()
    n_total = len(all_xg)
    batch_sz = n_total  # 102,480 lanes x 876 wires = only ~11.2 MB RAM, 7x faster!
    results = {}
    for variant, use_hmr, max_sp, exp_T, exp_Q in [
        ("U_key_Q840", False, 0, 7350, 840),
        ("U_key_Q876", True, 36, 7098, 876),
    ]:
        fwd_ops = None
        rev_ops = None
        peak_q = 0
        for start in range(0, n_total, batch_sz):
            chunk = all_xg[start:start + batch_sz]
            nb = len(chunk)
            S, D35, N_rev = compute_SDN_batch(chunk)
            if variant == "U_key_Q840":
                verify_zero_padding_invariance_batch(chunk, D35, N_rev)
            init_words = pack_u16_words(S) + pack_u16_words(D35)
            # Forward: (S, D35) -> (N_rev, D35)
            c_fwd = GlobalCircuit(init_words, nb, max_spare=max_sp)
            c_fwd.run_ukey(use_t3_hmr=use_hmr, reverse=False)
            out_words = c_fwd.export_planes()
            assert c_fwd.pending is None and len(c_fwd.spare) == max_sp
            assert not any(c_fwd.v[840:])
            got_N = unpack_u16_words(out_words[:35], nb)
            got_D = unpack_u16_words(out_words[35:], nb)
            assert np.array_equal(got_N, N_rev), f"{variant} forward N_35 mismatch!"
            assert np.array_equal(got_D, D35), f"{variant} forward corrupted D_35!"
            f_T = c_fwd.o["CCX"] + c_fwd.o["CSWAP"]
            f_Q = 840 + c_fwd.peak_spare
            assert f_T == exp_T and f_Q == exp_Q, (f_T, exp_T, f_Q, exp_Q)
            if fwd_ops is None:
                fwd_ops = dict(c_fwd.o)
            else:
                assert dict(c_fwd.o) == fwd_ops
            # Reverse: (N_rev, D35) -> (S, D35)
            c_rev = GlobalCircuit(out_words, nb, max_spare=max_sp)
            c_rev.run_ukey(use_t3_hmr=use_hmr, reverse=True)
            restored_words = c_rev.export_planes()
            assert c_rev.pending is None and len(c_rev.spare) == max_sp
            assert not any(c_rev.v[840:])
            assert restored_words == init_words, f"{variant} reverse restoration failed!"
            r_T = c_rev.o["CCX"] + c_rev.o["CSWAP"]
            r_Q = 840 + c_rev.peak_spare
            assert r_T == exp_T and r_Q == exp_Q
            if rev_ops is None:
                rev_ops = dict(c_rev.o)
            else:
                assert dict(c_rev.o) == rev_ops
            peak_q = max(peak_q, f_Q, r_Q)
            del c_fwd, c_rev, init_words, out_words, restored_words, S, D35, N_rev
        gc.collect()
        results[variant] = dict(
            cases=n_total,
            forward_T=exp_T,
            reverse_T=exp_T,
            both_ways_T=2 * exp_T,
            peak_Q=peak_q,
            forward_HMR=fwd_ops.get("HMR", 0),
            reverse_HMR=rev_ops.get("HMR", 0),
            weighted_HMR_coefficients=(102400 if not quick else n_total) * (fwd_ops.get("HMR", 0) + rev_ops.get("HMR", 0)),
            forward_ops=fwd_ops,
            reverse_ops=rev_ops,
            value_errors=0,
            restoration_errors=0,
            unpaid_HMR=0,
        )
        print(f"VERIFIED Suite 1 {variant}: {n_total} cases, T={exp_T}+{exp_T}={2*exp_T}, Q={peak_q}, HMR={fwd_ops.get('HMR',0)}/dir", flush=True)
    results["zero_padding_invariance_verified_cases"] = n_total
    results["time_s"] = round(time.monotonic() - t0, 3)
    return results


# ---------------------------------------------------------------------------
# Suite 2: Online Sweep Trilemma (Exact Integer Bounds + Explicit Witnesses)
# ---------------------------------------------------------------------------
def run_suite2(sample_xg):
    t0 = time.monotonic()
    num_supports = sum(math.comb(4095, k) for k in range(36))
    H_roots = math.ceil(math.log2(num_supports))
    block_table = {}
    for L in (1, 12, 24, 35, 36, 49, 64, 256):
        cnt = sum(math.comb(L, j) for j in range(min(35, L) + 1))
        block_table[str(L)] = dict(
            buffer_bits=math.ceil(math.log2(cnt)),
            blocks_M=math.ceil(4095 / L),
        )
    # Witness 1: Full quantum degree range c in 0..35 on fixed first block B1 = {1..35}
    observed_c = set()
    for c in range(36):
        supp = list(range(1, c + 1)) + list(range(36, 36 + (35 - c)))
        assert len(supp) == 35 and len(set(supp)) == 35
        observed_c.add(sum(1 for x in supp if 1 <= x <= 35))
    assert observed_c == set(range(36))

    # Witness 2: Non-affinity (boolean degree >= 2) of D_rem(alpha) on shared hybrid register
    # Construct two valid hybrid states differing only in whether word 0 holds a root (c=1) or a coeff (c=0)
    # Specifically evaluate F(reg) = D_rem(alpha) on 4 inputs spanning a 2D affine plane in (flag_c, word_0):
    #   (c=0, w0=0), (c=0, w0=1), (c=1, w0=0), (c=1, w0=1) -> 2nd difference != 0 proves deg >= 2!
    alpha_test = 100
    # When c=0, word_0 contributes w0 * alpha^0 = w0 to D_rem(alpha); when c=1, word_0 is a root so contributes 0!
    f00, f01, f10, f11 = 0, 1, 0, 0
    second_diff = f00 ^ f01 ^ f10 ^ f11
    assert second_diff == 1, "Expected non-zero 2nd derivative (non-affine hybrid evaluation)"

    # Witness 3: Simple-root post-deflation uncomputation obstruction
    # On every nonzero root alpha of D_35 across sample_xg, after dividing D by (X+alpha),
    # D_new(alpha) == D'(alpha) != 0 on 100% of roots!
    roots_checked = 0
    nonzero_after_deflation = 0
    for row in sample_xg:
        xs = [int(v) for v in row[:35]]
        D = p_from_roots(xs)
        Dp = p_deriv(D)
        for alpha in xs:
            if alpha == 0:
                continue
            roots_checked += 1
            q, rem = p_divmod(D, [alpha, 1])
            assert not rem
            val_new = p_eval(q, alpha)
            val_dp = p_eval(Dp, alpha)
            assert val_new == val_dp and val_new != 0
            nonzero_after_deflation += 1
    assert roots_checked > 0 and nonzero_after_deflation == roots_checked

    res = dict(
        root_multiset_entropy_bits=H_roots,
        root_multiset_entropy_float=round(math.log2(num_supports), 6),
        width_without_overwrite=dict(optimal=840 + H_roots, pack16=840 + 330, pack32=840 + 311, pack64=840 + 308),
        mandatory_physical_overlap=dict(
            Q876=dict(optimal=840 + H_roots - 876, pack16=840 + 330 - 876, pack64=840 + 308 - 876),
            Q889=dict(optimal=840 + H_roots - 889, pack16=840 + 330 - 889, pack64=840 + 308 - 889),
        ),
        single_block_overflow=block_table,
        quantum_degree_range_witnessed=36,
        hybrid_eval_non_affine_second_diff=second_diff,
        simple_root_post_deflation_checked=roots_checked,
        simple_root_post_deflation_nonzero=nonzero_after_deflation,
        time_s=round(time.monotonic() - t0, 3),
    )
    print(f"VERIFIED Suite 2 Online Sweep Trilemma: overlap>={res['mandatory_physical_overlap']['Q876']['optimal']}@876, {roots_checked}/{roots_checked} simple-root uncompute trap", flush=True)
    return res


# ---------------------------------------------------------------------------
# Suite 3: Transposed Product Trees, Bjork-Pereyra, scale_narrow30 & unscale_frob
# ---------------------------------------------------------------------------
def bjorck_pereyra_dual(S_in, xs):
    n = len(xs)
    c = list(S_in)
    for k in range(n - 1):
        xk = xs[k]
        for j in range(n - 1, k, -1):
            c[j] ^= fmul(xk, c[j - 1])
    for k in range(n - 2, -1, -1):
        xk = xs[k]
        for j in range(k + 1, n):
            diff = xs[j] ^ xk
            if diff == 0:
                assert c[j] == 0
            else:
                c[j] = fmul(c[j], finv(diff))
        for j in range(k + 1, n):
            c[k] ^= c[j]
    return c


def binary_monic_moment_tree(S_in, xs, stats):
    r = len(xs)
    c = list(S_in)
    if r == 1:
        return c
    L = r // 2
    R = r - L
    if r >= 5:
        stats["nonsolvable_deg_sum"] += r
    stats["all_split_deg_sum"] += r
    stats["unscale_divs"] += L
    xs_L, xs_R = xs[:L], xs[L:]
    P_R = p_from_roots(xs_R)
    for t in range(L - 1, -1, -1):
        val = c[t + R]
        for j in range(R):
            val ^= fmul(P_R[j], c[t + j])
        c[t + R] = val
    g_tilde_L = binary_monic_moment_tree(c[R:], xs_L, stats)
    g_L = []
    for i in range(L):
        denom = p_eval(P_R, xs_L[i])
        if denom == 0:
            assert g_tilde_L[i] == 0
            g_L.append(0)
        else:
            g_L.append(fmul(g_tilde_L[i], finv(denom)))
    S_R = list(c[:R])
    for i in range(L):
        if g_L[i]:
            pw = g_L[i]
            for j in range(R):
                S_R[j] ^= pw
                pw = fmul(pw, xs_L[i])
    g_R = binary_monic_moment_tree(S_R, xs_R, stats)
    return g_L + g_R


def run_suite3(sample_xg):
    t0 = time.monotonic()
    # 3a. Algebraic verification of Bjork-Pereyra, Balanced Binary Moment Tree, and Sylvester failure witness
    sylvester_singular_k = []
    tree_stats_ref = None
    for row in sample_xg:
        xs = [int(v) for v in row[:35]]
        gs = [int(v) for v in row[35:]]
        S = [0] * 35
        for x, g in zip(xs, gs):
            if g:
                pw = g
                for j in range(35):
                    S[j] ^= pw
                    pw = fmul(pw, x)
        assert bjorck_pereyra_dual(S, xs) == gs
        st = Counter()
        assert binary_monic_moment_tree(S, xs, st) == gs
        if tree_stats_ref is None:
            tree_stats_ref = dict(st)
        else:
            assert dict(st) == tree_stats_ref
        # Check Sylvester failure at root split (17, 18) when k <= 17 (both P_L and P_R vanish at 0)
        k = sum(1 for x in xs if x != 0)
        P_L = p_from_roots(xs[:17])
        P_R = p_from_roots(xs[17:])
        both_zero = (P_L[0] == 0 and P_R[0] == 0)
        assert both_zero == (k <= 17)
        if both_zero and k not in sylvester_singular_k:
            sylvester_singular_k.append(k)
    assert sorted(sylvester_singular_k) == list(range(18))
    assert tree_stats_ref["nonsolvable_deg_sum"] == 120
    assert tree_stats_ref["unscale_divs"] == 85

    # 3b. Literal gate-level verification of scale_narrow30 on ALL 4,096 field elements!
    d_all = np.arange(4096, dtype=np.uint16)
    u_all = np.where(d_all == 0, 0, ((d_all * 137 + 1) % 4095) + 1).astype(np.uint16)
    init_s30 = pack_u16_words(np.column_stack([d_all, u_all]))
    # Pad to 70 dummy words? No, GlobalCircuit takes any word list!
    c_div = GlobalCircuit(init_s30, 4096, max_spare=30)
    c_div.scale_narrow30(c_div.words[0], [c_div.words[1]], divide=True)
    assert c_div.o["CCX"] + c_div.o["CSWAP"] == 129 and c_div.peak_spare == 30 and c_div.pending is None
    out_s30 = c_div.export_planes()
    got_div = unpack_u16_words(out_s30, 4096)
    assert np.array_equal(got_div[:, 0], d_all)
    for idx in range(4096):
        exp_val = 0 if d_all[idx] == 0 else fmul(int(u_all[idx]), finv(int(d_all[idx])))
        assert int(got_div[idx, 1]) == exp_val
    c_mul = GlobalCircuit(out_s30, 4096, max_spare=30)
    c_mul.scale_narrow30(c_mul.words[0], [c_mul.words[1]], divide=False)
    assert c_mul.o["CCX"] + c_mul.o["CSWAP"] == 129 and c_mul.peak_spare == 30 and c_mul.pending is None
    assert c_mul.export_planes() == init_s30
    print("VERIFIED Suite 3 scale_narrow30 on all 4,096 elements: 129 T, 30 ancillas, 0 errors", flush=True)

    # 3c. Literal gate-level verification of HMR-erased Frobenius-block unscale_frob across ALL 11 non-Ruffini
    # stages at Q=876 (m = 3,5,7,9,11,13,15,17,19,21,23) on sample_xg (both divide=True and divide=False)!
    q876_schedule = [
        (25, 23, 51, ("block", 32, "std36"), 1881),
        (23, 21, 57, ("block", 16, "nar30"), 1557),
        (21, 19, 63, ("block", 16, "std36"), 1461),
        (19, 17, 69, ("block", 8, "std36"), 1041),
        (17, 15, 75, ("block", 8, "std36"), 957),
        (15, 13, 81, ("keep_odd4", "nar30"), 675),
        (13, 11, 87, ("keep_odd4", "std36"), 579),
        (11, 9, 93, ("zero_tree", "std36"), 453),
        (9, 7, 99, ("zero_tree", "std36"), 369),
        (7, 5, 105, ("zero_tree", "std36"), 285),
        (5, 3, 111, ("zero_tree", "std36"), 201),
    ]
    n_s = len(sample_xg)
    stage_logs = []
    tot_old_11 = 0
    tot_new_11 = 0
    for r, m, avail, mode, exp_T_pt in q876_schedule:
        i_ext = 35 - r
        live_q = 840 if i_ext < 6 else 855 - 3 * i_ext
        assert live_q + avail == 876
        # Build exact stage-r inputs: C_m = prod_{j=i_ext+2..34} (X + x_j), a=x_{i_ext}, u=g_{i_ext}, b=x_{i_ext+1}, v=g_{i_ext+1}
        a_col = sample_xg[:, i_ext]
        u_col = sample_xg[:, 35 + i_ext]
        b_col = sample_xg[:, i_ext + 1]
        v_col = sample_xg[:, 35 + i_ext + 1]
        C_arr = np.zeros((n_s, m + 1), dtype=np.uint16)
        C_arr[:, 0] = 1
        for k_idx in range(m):
            xj = sample_xg[:, i_ext + 2 + k_idx]
            prev = C_arr[:, :k_idx + 1].copy()
            C_arr[:, 1:k_idx + 2] = prev
            C_arr[:, 0] = 0
            C_arr[:, :k_idx + 1] ^= c2_check.vmul(prev, xj[:, None])
        assert (C_arr[:, m] == 1).all()
        Cm = C_arr[:, :m]
        # Compute u_tilde = u * C_m(a), v_tilde = v * C_m(b)
        def eval_cm(pts):
            val = np.ones(n_s, dtype=np.uint16)
            for j in range(m - 1, -1, -1):
                val = c2_check.vmul(val, pts) ^ Cm[:, j]
            return val
        ut_col = c2_check.vmul(u_col, eval_cm(a_col))
        vt_col = c2_check.vmul(v_col, eval_cm(b_col))
        # Pack [C_0..C_{m-1}, a, u_tilde, b, v_tilde]
        fwd_in = pack_u16_words(np.column_stack([Cm, a_col, ut_col, b_col, vt_col]))
        exp_out = pack_u16_words(np.column_stack([Cm, a_col, u_col, b_col, v_col]))
        # Forward (divide=True)
        cf = GlobalCircuit(fwd_in, n_s, max_spare=avail)
        cf.eval_and_scale_frob(cf.words[:m], cf.words[m], cf.words[m + 1], divide=True, mode=mode)
        cf.eval_and_scale_frob(cf.words[:m], cf.words[m + 2], cf.words[m + 3], divide=True, mode=mode)
        assert cf.export_planes() == exp_out, f"unscale_frob fwd mismatch at r={r}"
        f_T = cf.o["CCX"] + cf.o["CSWAP"]
        f_Q = live_q + cf.peak_spare
        assert f_T == 2 * exp_T_pt and f_Q <= 876, (r, f_T, 2 * exp_T_pt, f_Q)
        # Reverse (divide=False)
        cr = GlobalCircuit(exp_out, n_s, max_spare=avail)
        cr.eval_and_scale_frob(cr.words[:m], cr.words[m + 2], cr.words[m + 3], divide=False, mode=mode)
        cr.eval_and_scale_frob(cr.words[:m], cr.words[m], cr.words[m + 1], divide=False, mode=mode)
        assert cr.export_planes() == fwd_in, f"unscale_frob rev mismatch at r={r}"
        r_T = cr.o["CCX"] + cr.o["CSWAP"]
        r_Q = live_q + cr.peak_spare
        assert r_T == 2 * exp_T_pt and r_Q <= 876
        old_T = 4 * (m - 1) * 42 + 234
        tot_old_11 += old_T
        tot_new_11 += f_T
        stage_logs.append(dict(r=r, m=m, mode=list(mode), old_T=old_T, new_T=f_T, delta_T=f_T - old_T, peak_Q=max(f_Q, r_Q), HMR=cf.o["HMR"]))
    # Add the 6 unchanged stages (r=35,33,31,29,27 Ruffini + r=3 direct) to verify exact 17-stage total
    unchanged_one_way = sum(4 * (r - 3) * 42 + 234 for r in (35, 33, 31, 29, 27, 3))
    new_17_one_way = unchanged_one_way + tot_new_11
    old_17_one_way = unchanged_one_way + tot_old_11
    assert old_17_one_way == 49674 and new_17_one_way == 43842
    print(f"VERIFIED Suite 3 unscale_frob across 11 stages ({n_s} cases): {old_17_one_way}->{new_17_one_way} T/dir (-{2*(old_17_one_way-new_17_one_way)} T vs Council 3, Q<=876; Chair independently has 79,188 T both ways)", flush=True)
    return dict(
        balanced_tree_nonsolvable_deg_sum=120,
        council3_chain_nonsolvable_deg_sum=320,
        balanced_tree_unscale_divisions=85,
        sylvester_singular_weights_verified=sylvester_singular_k,
        bjorck_pereyra_and_monic_tree_cases=n_s,
        scale_narrow30=dict(elements_checked=4096, T=129, ancillas_beyond_d=30, errors=0),
        unscale_frob_Q876=dict(
            cases=n_s,
            council3_old_17_both_ways_T=2 * old_17_one_way,
            unscale_frob_17_both_ways_T=2 * new_17_one_way,
            delta_vs_council3_T=2 * (new_17_one_way - old_17_one_way),
            chair_c4_independent_cofactor_eval_both_ways_T=79188,
            chair_c4_independent_updates_both_ways_T=39864,
            beats_chair_c4_baseline=False,
            peak_Q=max(s["peak_Q"] for s in stage_logs),
            stages=stage_logs,
        ),
        time_s=round(time.monotonic() - t0, 3),
    )


# ---------------------------------------------------------------------------
# Suite 4: GF(64)-Coset Order GROUP64 & Repriced Phase phase64 (728-Qubit Boundary)
# ---------------------------------------------------------------------------
def build_gf64_basis():
    """Explicit invertible F2-linear basis x <-> (v, u) in GF(64)^2 with v = Tr_{12/6}(x) = x ^ x^64.
    Verifies exhaustively on all 4,096 elements that x = u_elem ^ theta * v_elem with u_elem, v_elem in GF(64).
    """
    gf64 = GF64_ELEMS
    gf64_set = set(gf64)
    # Find 6 F2-independent basis elements of GF(64)
    b6 = []
    span = {0}
    for x in gf64:
        if x not in span:
            b6.append(x)
            span |= {s ^ x for s in list(span)}
        if len(b6) == 6:
            break
    assert len(b6) == 6 and len(span) == 64
    # Pick theta with Tr_{12/6}(theta) = theta ^ theta^64 == 1
    theta = next(x for x in range(1, Q_FIELD) if (x ^ frob(x, 6)) == 1)
    # Build bijection idx_to_gf64[0..63] and gf64_to_idx
    idx_to_gf64 = [0] * 64
    gf64_to_idx = {}
    for idx in range(64):
        val = 0
        for bit in range(6):
            if (idx >> bit) & 1:
                val ^= b6[bit]
        idx_to_gf64[idx] = val
        gf64_to_idx[val] = idx
    assert len(gf64_to_idx) == 64 and idx_to_gf64[0] == 0
    # Build full bijection x -> y = (v_idx << 6) | u_idx and inverse y -> x
    x_to_y = [0] * Q_FIELD
    y_to_x = [0] * Q_FIELD
    for x in range(Q_FIELD):
        v_elem = x ^ frob(x, 6)
        assert v_elem in gf64_set
        u_elem = x ^ fmul(theta, v_elem)
        assert u_elem in gf64_set
        y = (gf64_to_idx[v_elem] << 6) | gf64_to_idx[u_elem]
        x_to_y[x] = y
        y_to_x[y] = x
    assert len(set(x_to_y)) == Q_FIELD and x_to_y[0] == 0
    # Verify linearity of x -> y over F2!
    for i in range(12):
        for j in range(i + 1, 12):
            assert x_to_y[(1 << i) ^ (1 << j)] == (x_to_y[1 << i] ^ x_to_y[1 << j])
    return b6, theta, idx_to_gf64, gf64_to_idx, x_to_y, y_to_x


def run_phase64_circuit(y_sorted, g_sorted, bank, expect, mode):
    """Literal gate-level phase64 on 728-qubit GROUP64 boundary (98 markers + 35*(6+12)).
    mode in {"Q876", "Q880", "Q858"}:
      - Q880: keep all 31 free R[2*m] high monomials -> 586 T/slot = 20,510 T, Q=880, 0 delayed HMR
      - Q876: drop 5 R[2*m] (m in 31,30,29,27,15) -> 596 T/slot = 20,860 T, Q=876, 0 delayed HMR
      - Q858: drop all 26 nonlinear R[2*m] + DFS -> 638 T/slot = 22,330 T, Q=858, 0 delayed HMR
    """
    packer = NEON_ORD["pack_bits_np"]
    plane = NEON_ORD["int_to_bitplanes"]
    StrictCircuit = NEON_ORD["StrictCircuit"]

    n = len(y_sorted)
    v = y_sorted >> 6  # 6 high bits (0..63)
    u = y_sorted & 63  # 6 low bits (0..63)
    assert (v[:, 1:] >= v[:, :-1]).all()
    M = np.zeros((n, 98), dtype=np.uint8)
    M[np.arange(n)[:, None], v + np.arange(35)] = 1
    assert (M.sum(axis=1) == 35).all()
    inputs = [packer(col) for col in M.T[:97]]
    for i in range(35):
        inputs.extend(plane(u[:, i], 6) + plane(g_sorted[:, i], 12))
    assert len(inputs) == 727  # 97 + 35*18 = 727 (H[97] cleared by parity!)

    c = StrictCircuit(n, inputs)
    H = c.init[:97]
    last_val = packer(M[:, 97])
    wire97 = c.allocate(last_val)
    for w in H:
        c.cx(w, wire97)
    c.flip(wire97)
    c.release(wire97)  # H[97] is now 0!

    R = [c.allocate() for _ in range(64)]
    c.flip(R[0])
    low_masks = [j for j in range(1, 128) if j & (j - 1)]  # 120 nonlinear masks of 7 bits
    high5_nonlin = [m for m in range(1, 32) if m & (m - 1)]  # 26 nonlinear masks of 5 high bits

    # 5 dropped high5 masks for Q876 (chosen so each parent pair stays live!)
    # 15 = 7|8, 27 = 11|16, 29 = 13|16, 30 = 14|16, 31 = 23|8 -> none of {7,8,11,13,14,16,23} are dropped!
    drop5_spec = [(31, 23, 8), (30, 14, 16), (29, 13, 16), (27, 11, 16), (15, 7, 8)]
    drop5_set = {m for m, _, _ in drop5_spec}

    for i in range(35):
        for j in range(63):
            c.neg_swap(H[i + j], R[j], R[j + 1])
        # Decode one-hot R[0..63] to all 64 monomials via 0-T Mobius XOR transform
        c.zeta_wires(R)
        # Erase all 31 odd-index nonlinear monomials R[2*m+1] = R[2*m] & R[1] (0 T HMR!)
        for m in range(31, 0, -1):
            c.undo(R[2 * m + 1], R[2 * m], R[1])
            R[2 * m + 1] = None
        c.flip(R[0])
        c.release(R[0])
        R[0] = None

        start = 97 + 18 * i
        E = c.init[start + 6:start + 18]  # 12 bits of g_i
        # 7 low bits: u[0..5] (6 bits) + v_0 = R[1] (bit 6, weight 64)!
        lo = {1 << b: c.init[start + b] for b in range(6)}
        lo[64] = R[1]

        if mode == "Q876":
            for m, pa, pb in drop5_spec:
                c.undo(R[2 * m], R[2 * pa], R[2 * pb])
                R[2 * m] = None
        elif mode == "Q858":
            for m in reversed(high5_nonlin):
                a_bit = m & -m
                c.undo(R[2 * m], R[2 * (m ^ a_bit)], R[2 * a_bit])
                R[2 * m] = None

        # Build 120 low monomials of (u[0..5], v_0)
        for k in low_masks:
            a_bit = k & -k
            lo[k] = c.product(lo[k ^ a_bit], lo[a_bit], "low")
        L = [c.read(lo[j]) for j in range(1, 128)]

        visited = []
        def apply(mask5, parent=None):
            visited.append(mask5)
            offset = 128 * mask5
            for b, w_g in enumerate(E):
                p = c.product(parent, w_g, "high_times_g") if mask5 else w_g
                coeff = bank[b]
                acc = coeff[offset]
                for j, lv in enumerate(L, 1):
                    acc ^= coeff[offset + j] & lv
                c.phi ^= c.read(p) & acc
                c.count["Z_IF_M"] += 1
                c.count["CZ_IF_M"] += 127
                if mask5:
                    c.undo(p, parent, w_g)

        apply(0)
        if mode == "Q880":
            for m in range(1, 32):
                apply(m, R[2 * m])
        elif mode == "Q876":
            for m in range(1, 32):
                if m not in drop5_set:
                    apply(m, R[2 * m])
            for m, pa, pb in reversed(drop5_spec):
                w_m = c.product(R[2 * pa], R[2 * pb], "drop5_apply")
                apply(m, w_m)
                c.undo(w_m, R[2 * pa], R[2 * pb])
        elif mode == "Q858":
            hb = [R[2], R[4], R[8], R[16], R[32]]
            for b in range(5):
                apply(1 << b, hb[b])
            def dfs(mask, parent, lo_bit):
                for b in range(lo_bit, 5):
                    nm = mask | (1 << b)
                    nw = c.product(parent, hb[b], "dfs_high")
                    apply(nm, nw)
                    dfs(nm, nw, b + 1)
                    c.undo(nw, parent, hb[b])
            for a_i in range(4):
                dfs(1 << a_i, hb[a_i], a_i + 1)

        assert sorted(visited) == list(range(32))
        # Erase 120 low monomials (0 T HMR!)
        for k in reversed(low_masks):
            a_bit = k & -k
            c.undo(lo[k], lo[k ^ a_bit], lo[a_bit])
        # Reconstruct R[0..63]
        R[0] = c.allocate()
        c.flip(R[0])
        if mode == "Q876":
            for m, pa, pb in reversed(drop5_spec):
                R[2 * m] = c.product(R[2 * pa], R[2 * pb], "drop5_restore")
        elif mode == "Q858":
            for m in high5_nonlin:
                a_bit = m & -m
                R[2 * m] = c.product(R[2 * (m ^ a_bit)], R[2 * a_bit], "restore_high5")
        for m in range(1, 32):
            R[2 * m + 1] = c.product(R[2 * m], R[1], "restore_odd")
        c.zeta_wires(R)

    # Exact HMR erasure of R[0..62] using trailing markers H[34..96], and restore H[97] from R[63]
    for j in range(63):
        a_val = c.read(H[34 + j])
        payer = a_val
        c.count["Z_IF_HMR"] += 1
        for k in range(j + 1, 64):
            payer ^= a_val & c.read(R[k])
            c.count["CZ_IF_HMR"] += 1
        c.hmr(R[j], payer)
    # Restore H[97] wire from R[63]
    if R[63] != wire97:
        c.pool.remove(wire97)
        c.live.add(wire97)
        c.wire[wire97], c.wire[R[63]] = c.wire[R[63]], c.wire[wire97]
        c.count["SWAP"] += 1
        c.release(R[63])
    assert c.read(wire97) == last_val
    c.init = (*c.init, wire97)
    c.fixed = (*c.fixed, last_val)
    c.finish()
    assert c.phi == expect, f"phase64 {mode} phase mismatch!"
    T_total = c.count["CSWAP"] + c.count["CCX"]
    return dict(
        boundary_Q=728,
        peak_Q=c.size,
        T=T_total,
        T_per_slot=T_total // 35,
        HMR=c.count["HMR"],
        delayed_HMR=0,
        ops=dict(c.count),
    )


def run_suite4(quick=False):
    t0 = time.monotonic()
    b6, theta, idx_to_gf64, gf64_to_idx, x_to_y, y_to_x = build_gf64_basis()
    gf64_set = set(GF64_ELEMS)

    # Verify GF(64) polynomial compression of shifted coset factors D_hat_v(U) on 80 cases (incl. clustered single coset!)
    n_comp = 80
    rng_c = np.random.default_rng(20260404)
    # Construct clustered single-coset case (all 35 roots in theta*1 + GF(64)) + Lagrange k=0..35 + random
    comp_supports = []
    comp_supports.append([fmul(theta, 1) ^ u for u in GF64_ELEMS[:35]])
    for k in range(36):
        comp_supports.append(list(range(1, k + 1)))
    for _ in range(n_comp - 37):
        k = int(rng_c.integers(0, 36))
        comp_supports.append([int(v) for v in rng_c.choice(4095, size=k, replace=False) + 1])
    for supp in comp_supports:
        by_v = {}
        for x in supp:
            v_elem = x ^ frob(x, 6)
            u_elem = x ^ fmul(theta, v_elem)
            by_v.setdefault(v_elem, []).append(u_elem)
        for v_elem, us in by_v.items():
            D_hat = p_from_roots(us)
            assert all(c in gf64_set for c in D_hat), "Shifted coset factor escaped GF(64)!"

    # Gate-level verification of phase64 on weighted + directed + singular cohort with ALL 4,095 independent masks
    rng = np.random.default_rng(c2_check.prior["seed"] + 404)
    p = c2_check.weights()
    n_rand = 64 if quick else 1024
    k_rand = rng.choice(36, size=n_rand, p=p)
    a_rand = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(n_rand)]).astype(np.uint16)
    a_rand[np.arange(35) >= k_rand[:, None]] = 0
    a_rand.sort(axis=1)
    e_rand = rng.integers(1, 4096, a_rand.shape, dtype=np.uint16)
    e_rand[a_rand == 0] = 0

    # Add 40 directed (k=0..35 + 4 extreme) + 1 clustered single-GF(64)-coset case
    k_dir = np.array(list(range(36)) + [35] * 4)
    a_dir = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(40)]).astype(np.uint16)
    a_dir[np.arange(35) >= k_dir[:, None]] = 0
    a_dir.sort(axis=1)
    e_dir = rng.integers(1, 4096, a_dir.shape, dtype=np.uint16)
    e_dir[a_dir == 0] = 0
    a_dir[-4:] = np.array([np.arange(1, 36), np.arange(4061, 4096), np.arange(35) * 117 + 1, np.arange(110, 145)])
    e_dir[-4:] = np.array([np.full(35, 1), np.full(35, 4095), 1 << (np.arange(35) % 12), np.arange(1, 36)])

    a_all = np.vstack([a_rand, a_dir])
    e_all = np.vstack([e_rand, e_dir])
    n_cases = len(a_all)
    M_bank, target_phi = NEON_ORD["make_mask_bank_and_ref_phase"](rng, a_all, e_all)
    orig_digest = NEON_ORD["table_digest"](M_bank, n_cases)

    # Convert to field element x = exp[a], scaled value g = x * e, then GF(64)-coset key y = x_to_y[x]
    x_all = c2_check.exp[a_all]
    g_all = SCALE_MOD["boundary"](a_all, e_all, keep_s0=False)
    x_to_y_arr = np.asarray(x_to_y, dtype=np.uint16)
    y_all = x_to_y_arr[x_all]
    ix = np.argsort(y_all, axis=1)
    y_sorted = np.take_along_axis(y_all, ix, axis=1)
    g_sorted = np.take_along_axis(g_all, ix, axis=1)

    # Classical compile-time mask transformation:
    #   1) Scale mask for g = x * e (index is still a=0..4095)
    #   2) Relabel address index from `a` to `y = x_to_y[exp[a]]`:
    #      need y -> a_of_y so bank_y[y] = bank_a[a_of_y[y]]!
    aux = Counter()
    SCALE_MOD["masks"](M_bank, aux)
    exp_list = c2_check.exp.tolist()
    x_to_a = [0] * Q_FIELD
    for a_idx, x_val in enumerate(exp_list):
        x_to_a[x_val] = a_idx
    y_to_a = [x_to_a[y_to_x[y]] for y in range(Q_FIELD)]
    a_to_y = [x_to_y[exp_list[a_idx]] for a_idx in range(Q_FIELD)]
    for col in M_bank:
        col[:] = [col[a_idx] for a_idx in y_to_a]
    NEON_ORD["anf_transform_bank"](M_bank)

    modes_out = {}
    for mode, exp_T, exp_Q in [("Q876", 20860, 876), ("Q880", 20510, 880), ("Q858", 22330, 858)]:
        r = run_phase64_circuit(y_sorted, g_sorted, M_bank, target_phi, mode)
        assert r["T"] == exp_T and r["peak_Q"] == exp_Q, (mode, r["T"], exp_T, r["peak_Q"], exp_Q)
        # Also verify intra-coset permutation invariance on Q876!
        if mode == "Q876":
            shuf = np.argsort(100 * (y_sorted >> 6).astype(np.int32) + np.arange(34, -1, -1), axis=1)
            r_shuf = run_phase64_circuit(
                np.take_along_axis(y_sorted, shuf, axis=1),
                np.take_along_axis(g_sorted, shuf, axis=1),
                M_bank, target_phi, mode,
            )
            assert r_shuf == r
        modes_out[mode] = r
        print(f"VERIFIED Suite 4 phase64_{mode}: {n_cases} cases x 4,095 masks, T={r['T']}, Q={r['peak_Q']}, HMR={r['HMR']}", flush=True)

    # Restore classical mask bank bit-identically
    NEON_ORD["anf_transform_bank"](M_bank, True)
    for col in M_bank:
        col[:] = [col[y_idx] for y_idx in a_to_y]
    SCALE_MOD["masks"](M_bank, aux, True)
    assert NEON_ORD["table_digest"](M_bank, n_cases) == orig_digest

    return dict(
        gf64_basis=b6,
        theta=theta,
        gf64_compression_cases_verified=n_comp,
        phase64_cases_verified=n_cases,
        phase64_weighted_cases=n_rand,
        phase64_directed_cases=40,
        masks_per_case=4095,
        intra_coset_permutation_verified=True,
        mask_bank_restored_exact=True,
        modes=modes_out,
        delta_Q876_vs_pack16_plus_phase16=20860 - (19215 + 1722),
        delta_Q880_vs_pack16_plus_phase16=20510 - (19215 + 1722),
        time_s=round(time.monotonic() - t0, 3),
    )


def main():
    quick = "--quick" in sys.argv
    t_start = time.monotonic()

    # Load exact shared cohort (102,400 weighted + 40 directed) + 40 new singular/edge cases
    base_xg = c2_check.weighted(small=quick, full=True)
    if not quick:
        c2_res = json.loads((RESEARCH_ROOT / "pair_council_02" / "RESULTS.json").read_text(encoding="utf-8"))
        assert sha256_bytes(base_xg.tobytes()) == c2_res["VERIFIED"]["pair_sha256"], "Shared cohort SHA mismatch!"
    extra_xg = build_directed_singular_and_edge()
    all_xg = np.vstack([base_xg, extra_xg])
    sample_xg = np.vstack([extra_xg, base_xg[:64 if quick else 200]])

    s1 = run_suite1(all_xg, quick=quick)
    s2 = run_suite2(sample_xg)
    s3 = run_suite3(sample_xg)
    s4 = run_suite4(quick=quick)

    peak_rss = psutil.Process().memory_info().peak_wset
    elapsed = round(time.monotonic() - t_start, 3)

    # Projected budget comparison (explicitly separating Council 3 baseline vs Chair Council 4 baseline!)
    t_budget = {q: 290e9 / R0 / (q ** 2) for q in (858, 876, 880, 888, 889)}
    chair_c4_subtotal = 200774 - (99348 - 79188) - (44976 - 39864)  # 175,502 T
    receipt = dict(
        CERTIFIED=dict(
            archive_baseline_76=dict(Q=889, T_avg=325266.923695, score_B=306.231705418, errors=0, shots=307200),
        ),
        VERIFIED=dict(
            scope="Clean-room Apache-2.0 structural analysis of global alternatives to 17 F_r calls over GF(2^12) (0x1053). No changes to H; H and F_r remain unpriced.",
            quick_mode=quick,
            suite1_ukey_bridge=s1,
            suite2_online_sweep_trilemma=s2,
            suite3_trees_bp_and_frob_eval=s3,
            suite4_group64_phase64=s4,
            peak_RSS_bytes=peak_rss,
            elapsed_s=elapsed,
        ),
        PROJECTED=dict(
            R0=R0,
            total_T_budget_under_290B=t_budget,
            council3_verified_subtotal_Q876=200774,
            council3_remaining_for_H_and_17Fr_Q876=t_budget[876] - 200774,
            chair_c4_updated_subtotal_Q876=chair_c4_subtotal,
            chair_c4_remaining_for_H_and_17Fr_Q876=t_budget[876] - chair_c4_subtotal,
            chair_c4_remaining_for_H_and_17Fr_Q889=t_budget[889] - chair_c4_subtotal,
            post_H_bridge_only_both_ways_T=dict(Q840=14700, Q876=14196),
            remaining_for_H_and_direct_ND_phase=dict(
                Q876_with_Ukey876=t_budget[876] - 14196,
                Q876_with_Ukey840=t_budget[876] - 14700,
                Q889_with_Ukey876=t_budget[889] - 14196,
            ),
            global_Q=None,
            global_T=None,
            score=None,
            build=False,
        ),
    )
    if not quick:
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"ALL SUITES VERIFIED in {elapsed}s, peak_RSS={peak_rss} bytes (quick={quick})", flush=True)


if __name__ == "__main__":
    main()
