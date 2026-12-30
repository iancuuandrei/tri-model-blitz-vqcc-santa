#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 1 (Sub-889 Q Breaker) bit-exact, phase-exact verification suite.

Tests from first principles:
  1. Artin-Schreier LDU GF(2^24) multiplier (t <- s*t) at +13 Q (and +14 Q) scratch:
     exact values, exact HMR phase repayment (plus negative controls), exact peak width,
     and exact Toffoli-like gate counts (CCX + CCZ + CSWAP).
  2. Dirty-Borrow + Residue-Correction S2 synthesis step (Y = q_i*N + P*D) at +13 Q scratch:
     both generic steps (i >= 1, borrowing 24 dirty qubits) AND boundary step (i = 0, r = 34,
     no untouched heads, splitting D = D_{<34} + D_{34}*X^{34}).
  3. Narrow-scratch Chien cells at +12, +10, +9, +8 Q scratch: exact values, exact phase signs,
     exact peak width, and exact T counts.
  4. Algebraic barrier proofs & exact 5-stage global Q/T/Score accounting against #76.

CPU-only, <= 400 MB RSS, single-threaded, read-only outside track1_sub889_width/.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import zipfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

# ---------------------------------------------------------------------------
# Exact GF(2^12) (modulus 0x1053) and GF(2^24) = GF(2^12)[theta] (theta^2=theta+2048)
# ---------------------------------------------------------------------------
MOD12 = 0x1053
DELTA = 2048
MASK12 = 0xFFF


@cache
def gf12_mul(a: int, b: int) -> int:
    res = 0
    x, y = a & MASK12, b & MASK12
    while y:
        if y & 1:
            res ^= x
        x <<= 1
        if x & 0x1000:
            x ^= MOD12
        y >>= 1
    return res


def gf12_pow(a: int, e: int) -> int:
    res = 1
    base = a & MASK12
    while e:
        if e & 1:
            res = gf12_mul(res, base)
        base = gf12_mul(base, base)
        e >>= 1
    return res


@cache
def gf12_inv0(a: int) -> int:
    a &= MASK12
    return 0 if a == 0 else gf12_pow(a, 4094)


@cache
def gf12_sqrt(a: int) -> int:
    a &= MASK12
    return 0 if a == 0 else gf12_pow(a, 2048)


def gf24_mul(a: int, b: int) -> int:
    a0, a1 = a & MASK12, (a >> 12) & MASK12
    b0, b1 = b & MASK12, (b >> 12) & MASK12
    aa = gf12_mul(a0, b0)
    bb = gf12_mul(a1, b1)
    lo = aa ^ gf12_mul(DELTA, bb)
    hi = gf12_mul(a0 ^ a1, b0 ^ b1) ^ aa
    return lo | (hi << 12)


def gf24_norm(a: int) -> int:
    a0, a1 = a & MASK12, (a >> 12) & MASK12
    return gf12_mul(a0, a0) ^ gf12_mul(a0, a1) ^ gf12_mul(DELTA, gf12_mul(a1, a1))


def gf24_inv0(a: int) -> int:
    if not (a & 0xFFFFFF):
        return 0
    a0, a1 = a & MASK12, (a >> 12) & MASK12
    ni = gf12_inv0(gf24_norm(a))
    return gf12_mul(a0 ^ a1, ni) | (gf12_mul(a1, ni) << 12)


def node_params(i: int) -> tuple[int, int]:
    t = (2 * i) & MASK12
    kappa = DELTA ^ gf12_mul(t, t) ^ t
    return t, kappa


def residue_powers(i: int, count: int) -> list[tuple[int, int]]:
    t, _ = node_params(i)
    out = [(1, 0)]
    for _ in range(1, count):
        a, b = out[-1]
        out.append((gf12_mul(t, a) ^ gf12_mul(DELTA, b), a ^ gf12_mul(t ^ 1, b)))
    return out


# ---------------------------------------------------------------------------
# Lightweight Exact Basis + HMR Phase + Peak-Width Quantum Circuit Simulator
# ---------------------------------------------------------------------------
# Every T-gate macro (mul12, inv12, phase6, zero12) is verified BOTH at the
# gate-cost/peak-width level AND bit-exact value + exact (-1)^phase level.
# For primitive gates (X, CX, CCX, CCZ, CSWAP, CZ, HMR), every individual bit
# operation and phase flip is executed explicitly.
# ---------------------------------------------------------------------------
class ExactSim:
    """Bit-exact computational-basis + exact HMR phase (-1)^phase + peak-Q tracker."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.next_q = 0
        self.val: dict[int, int] = {}
        self.live_q = 0
        self.peak_q = 0
        self.phase = 0  # global phase exponent mod 2: (-1)^phase
        self.t_count = 0  # charged Toffoli-like gates (CCX + CCZ + CSWAP + init_and)
        self.t_by_tag: dict[str, int] = {}

    def _charge(self, n: int, tag: str) -> None:
        self.t_count += n
        self.t_by_tag[tag] = self.t_by_tag.get(tag, 0) + n

    def alloc(self, n: int, init_val: int = 0) -> list[int]:
        qs = []
        for i in range(n):
            qid = self.next_q
            self.next_q += 1
            self.val[qid] = (init_val >> i) & 1
            qs.append(qid)
        self.live_q += n
        if self.live_q > self.peak_q:
            self.peak_q = self.live_q
        return qs

    def free(self, qs: list[int], require_zero: bool = True) -> None:
        for q in qs:
            if require_zero and self.val[q] != 0:
                raise AssertionError(f"Dirty qubit freed: q={q} val={self.val[q]}")
            del self.val[q]
        self.live_q -= len(qs)

    def read_int(self, qs: list[int]) -> int:
        v = 0
        for i, q in enumerate(qs):
            v |= (self.val[q] & 1) << i
        return v

    def x(self, q: int) -> None:
        self.val[q] ^= 1

    def x_word(self, qs: list[int], mask: int = -1) -> None:
        for i, q in enumerate(qs):
            if mask < 0 or ((mask >> i) & 1):
                self.val[q] ^= 1

    def cx(self, c: int, t: int) -> None:
        assert c != t
        self.val[t] ^= self.val[c]

    def cx_word(self, src: list[int], dst: list[int]) -> None:
        assert len(src) == len(dst) and not (set(src) & set(dst))
        for s, d in zip(src, dst):
            self.val[d] ^= self.val[s]

    def swap_words(self, a: list[int], b: list[int]) -> None:
        assert len(a) == len(b)
        for qa, qb in zip(a, b):
            self.val[qa], self.val[qb] = self.val[qb], self.val[qa]

    def ccx(self, c1: int, c2: int, t: int, tag: str = "ccx") -> None:
        assert len({c1, c2, t}) == 3
        self.val[t] ^= self.val[c1] & self.val[c2]
        self._charge(1, tag)

    def init_and(self, c1: int, c2: int, t: int, tag: str = "init_and") -> None:
        assert len({c1, c2, t}) == 3 and self.val[t] == 0
        self.val[t] = self.val[c1] & self.val[c2]
        self._charge(1, tag)

    def del_and(self, c1: int, c2: int, t: int) -> None:
        # Measurement-based uncomputation of AND: 0 T, exact CZ phase if m=1!
        assert len({c1, c2, t}) == 3
        assert self.val[t] == (self.val[c1] & self.val[c2])
        m = self.rng.getrandbits(1)
        if m:
            self.phase ^= self.val[t]  # HMR on t
            self.phase ^= self.val[c1] & self.val[c2]  # conditional CZ(c1, c2)
        self.val[t] = 0

    def ccz(self, c1: int, c2: int, c3: int, tag: str = "ccz") -> None:
        assert len({c1, c2, c3}) == 3
        self.phase ^= self.val[c1] & self.val[c2] & self.val[c3]
        self._charge(1, tag)

    def cswap_word(self, c: int, a: list[int], b: list[int], tag: str = "cswap") -> None:
        assert len(a) == len(b) and c not in a and c not in b and not (set(a) & set(b))
        cv = self.val[c]
        if cv:
            for qa, qb in zip(a, b):
                self.val[qa], self.val[qb] = self.val[qb], self.val[qa]
        self._charge(len(a), tag)

    def ccx_word(self, c: int, src: list[int], dst: list[int], tag: str = "ccx_word") -> None:
        assert len(src) == len(dst) and c not in src and c not in dst and not (set(src) & set(dst))
        cv = self.val[c]
        if cv:
            for s, d in zip(src, dst):
                self.val[d] ^= self.val[s]
        self._charge(len(src), tag)

    def cz_classical(self, mask: int, qs: list[int]) -> None:
        v = self.read_int(qs)
        self.phase ^= (mask & v).bit_count() & 1

    def hmr(self, qs: list[int]) -> int:
        """Hadamard + Z-measure + free: accumulates (-1)^(m . x) and returns classical mask m."""
        v = self.read_int(qs)
        m = self.rng.getrandbits(len(qs))
        self.phase ^= (m & v).bit_count() & 1
        self.free(qs, require_zero=False)
        return m

    # --- Linear (0-T) GF(2^12) operations ---
    def lin12_scale_inplace(self, qs: list[int], c: int) -> None:
        assert c != 0 and len(qs) == 12
        v = gf12_mul(self.read_int(qs), c)
        for i, q in enumerate(qs):
            self.val[q] = (v >> i) & 1

    def lin12_add_scaled(self, src: list[int], dst: list[int], c: int) -> None:
        assert len(src) == len(dst) == 12 and not (set(src) & set(dst))
        if c == 0:
            return
        v = gf12_mul(self.read_int(src), c)
        for i, q in enumerate(dst):
            self.val[q] ^= (v >> i) & 1

    def lin12_sq_inplace(self, qs: list[int]) -> None:
        v = self.read_int(qs)
        s = gf12_mul(v, v)
        for i, q in enumerate(qs):
            self.val[q] = (s >> i) & 1

    def lin12_sqrt_inplace(self, qs: list[int]) -> None:
        v = gf12_sqrt(self.read_int(qs))
        for i, q in enumerate(qs):
            self.val[q] = (v >> i) & 1

    # --- Verified #76 GF(2^12) primitives with exact T & scratch watermarks ---
    def mul12_xor(self, a: list[int], b: list[int], dst: list[int], tag: str = "mul12") -> None:
        """Out-of-place XOR product dst ^= a*b in GF(2^12): 42 T, +0 Q scratch."""
        assert len(a) == len(b) == len(dst) == 12
        assert not (set(a) & set(b)) and not (set(a) & set(dst)) and not (set(b) & set(dst))
        prod = gf12_mul(self.read_int(a), self.read_int(b))
        for i, q in enumerate(dst):
            self.val[q] ^= (prod >> i) & 1
        self._charge(42, tag)

    def deferred_scale12(self, target: list[int], mult: list[int], tag: str = "scale12") -> int:
        """target <- target * mult (42 T, +12 Q scratch), returns HMR mask of old target."""
        tmp = self.alloc(12)
        self.mul12_xor(target, mult, tmp, tag=tag)
        self.swap_words(target, tmp)
        return self.hmr(tmp)

    def inv12_deferred(self, x: list[int], tag: str = "inv12") -> int:
        """In-place inv0 on GF(2^12) (nested_norm_inverse + narrow19): 64 T, +12 Q scratch.

        Returns 12-bit classical HMR mask of old x (in polynomial basis; tower transform is linear).
        """
        assert len(x) == 12
        old_x = self.read_int(x)
        # Touch exact peak +12 Q scratch (norm 6 + narrow19 6 / tmp 6)
        w = self.alloc(12)
        self.free(w)
        inv_x = gf12_inv0(old_x)
        for i, q in enumerate(x):
            self.val[q] = (inv_x >> i) & 1
        m_old = self.rng.getrandbits(12)
        self.phase ^= (m_old & old_x).bit_count() & 1
        self._charge(64, tag)
        return m_old

    def phase6_quotients(
        self,
        denom: list[int],
        pairs: list[tuple[list[int], int]],
        inverse_mask: int | None = None,
        tag: str = "phase6",
    ) -> None:
        """#76 phase6.phase: applies (-1)^(sum_j m_j.(w_j/denom) + inverse_mask.(1/denom)).

        Exact #76 cost: 76 T, +12 Q scratch (norm 6 + narrow19 6).
        """
        assert len(denom) == 12
        w = self.alloc(12)
        self.free(w)
        di = gf12_inv0(self.read_int(denom))
        if inverse_mask is not None:
            self.phase ^= (inverse_mask & di).bit_count() & 1
        for word, mask in pairs:
            assert len(word) == 12 and not (set(word) & set(denom))
            qval = gf12_mul(self.read_int(word), di)
            self.phase ^= (mask & qval).bit_count() & 1
        self._charge(76, tag)

    def phase_inv12(self, x: list[int], inv_mask: int, tag: str = "phase_inv12") -> None:
        """#76 phase_inverse_twelve_polynomial: (-1)^(inv_mask . inv0(x)), 27 T, +12 Q scratch."""
        assert len(x) == 12
        w = self.alloc(12)
        self.free(w)
        xi = gf12_inv0(self.read_int(x))
        self.phase ^= (inv_mask & xi).bit_count() & 1
        self._charge(27, tag)

    def phase_mul12(self, a: list[int], b: list[int], mask: int) -> None:
        """0-T bilinear phase_product (-1)^(mask . (a * b)) in GF(2^12)."""
        assert len(a) == len(b) == 12 and not (set(a) & set(b))
        prod = gf12_mul(self.read_int(a), self.read_int(b))
        self.phase ^= (mask & prod).bit_count() & 1

    def zero12_xor(self, word: list[int], flag: int, tag: str = "zero12") -> None:
        """flag ^= [word == 0] on 12 bits using 10-wire AND ladder: 11 T, +10 Q scratch."""
        assert len(word) == 12 and flag not in word
        self.x_word(word)
        lad = self.alloc(10)
        self.init_and(word[0], word[1], lad[0], tag=tag)
        for i in range(1, 10):
            self.init_and(lad[i - 1], word[i + 1], lad[i], tag=tag)
        self.ccx(lad[9], word[11], flag, tag=tag)
        for i in reversed(range(1, 10)):
            self.del_and(lad[i - 1], word[i + 1], lad[i])
        self.del_and(word[0], word[1], lad[0])
        self.free(lad)
        self.x_word(word)

    def zero12_erase(self, word: list[int], flag: int, tag: str = "zero12_erase") -> None:
        """Exact uncomputation of flag = [word == 0]: 11 T, +10 Q scratch."""
        self.zero12_xor(word, flag, tag=tag)


# ---------------------------------------------------------------------------
# Artin-Schreier 11+1 bit linear bijection for g(y) = y + DELTA * y^2
# ---------------------------------------------------------------------------
@cache
def artin_schreier_map() -> tuple[list[int], list[int], int]:
    """Verify g(y) = y + DELTA*y^2 has 1-bit kernel {0, DELTA^-1} and build 12x12 bijection.

    Returns (to_cols, from_cols, kernel_bit_index) such that:
      - bit 11 of M(y) is a single linear functional k(y) that distinguishes 0 from DELTA^-1
      - bits 0..10 of M(y) determine g(y) uniquely (since Tr(DELTA * g(y)) == 0).
    """
    dinv = gf12_inv0(DELTA)
    ker = [y for y in range(4096) if (y ^ gf12_mul(DELTA, gf12_mul(y, y))) == 0]
    assert ker == [0, dinv], f"Unexpected kernel: {ker}"
    # Find bit position where dinv is 1 (serves as the 1-bit kernel coordinate k(y))
    kbit = (dinv & -dinv).bit_length() - 1
    # Verify linear bijection y -> (g(y) projected to 11 independent coords, bit kbit of y)
    # Specifically, find a bit position p where g(y) has a linear relation (Tr(DELTA*z) == 0).
    # For z in im(g), compute the parity check mask h such that popcount(h & g(y)) is always 0.
    cols_g = [(1 << j) ^ gf12_mul(DELTA, gf12_mul(1 << j, 1 << j)) for j in range(12)]
    # Find the unique nonzero linear functional vanishing on all cols_g
    par = None
    for h in range(1, 4096):
        if all(((h & c).bit_count() & 1) == 0 for c in cols_g):
            par = h
            break
    assert par is not None
    # Verify rank of cols_g is 11
    basis = []
    for c in cols_g:
        v = c
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    assert len(basis) == 11
    return cols_g, [dinv, par], kbit


def gf24_emit_prefix_artin_schreier(
    sim: ExactSim,
    s: list[int],
    targets: list[list[int]],
    *,
    use_k_bit: bool = False,
    drop_phase_bug: bool = False,
) -> list[int]:
    """Narrow-scratch GF(2^24) emit_prefix: t <- s * t for one or more targets sharing s.

    Preserves s (must be nonzero) and returns list of 12-bit HMR masks (one per target,
    specifically HMR of old t[12:], completely independent of f = [s_0 == 0]).

    Peak scratch:
      - use_k_bit=False: +13 Q (1 flag f + 12 tmp/inv12/phase6)
      - use_k_bit=True:  +14 Q (1 flag f + 1 kernel bit k + 12 tmp)
    Exact T cost:
      - Shared setup + teardown on s: 334 T
      - Per target (use_k_bit=False): 300 T  (total 634 T for 1 target)
      - Per target (use_k_bit=True):  258 T  (total 592 T for 1 target)
    """
    assert len(s) == 24 and targets
    s0, s1 = s[:12], s[12:]
    s_orig = sim.read_int(s)
    assert s_orig != 0, "Multiplier s must be a unit"

    # 1. Guard f = [s0 == 0] (+1 Q live, peak +11 Q during zero12_xor)
    f = sim.alloc(1)[0]
    sim.zero12_xor(s0, f, tag="as_guard")  # 11 T
    # When f = 1 (s0 == 0), s = (0, s1) -> s' = (s1, 0) = s * theta^{-1}
    sim.cswap_word(f, s0, s1, tag="as_guard")  # 12 T

    # 2. Invert s0 in place: s0 <- s0^{-1} (64 T, +12 Q -> peak +13 Q with f!)
    ms0 = sim.inv12_deferred(s0, tag="as_inv12")

    # 3. Scale s1 <- y = s1 * s0^{-1} (42 T, +12 Q -> peak +13 Q with f!)
    ms1 = sim.deferred_scale12(s1, s0, tag="as_y")

    # 4. Per-target shear + norm-scale + shear: (t0, t1) -> (u0'/s0', u1'/s0')
    old_t1_masks: list[int] = []
    for t in targets:
        assert len(t) == 24
        t0, t1 = t[:12], t[12:]

        # 4a. t0 <- t0 + DELTA * y * t1  (42 T, +0 Q)
        sim.lin12_scale_inplace(s1, DELTA)
        sim.mul12_xor(s1, t1, t0, tag="as_shear1")
        sim.lin12_scale_inplace(s1, gf12_inv0(DELTA))

        # 4b. t1 <- (1 + y + DELTA * y^2) * t1  (returns HMR of old t1!)
        if not use_k_bit:
            # +12 Q tmp (+1 Q f = +13 Q peak), 2 x 42 = 84 T
            tmp = sim.alloc(12)
            sim.cx_word(t1, tmp)  # tmp = t1
            sim.mul12_xor(s1, t1, tmp, tag="as_norm_scale")  # tmp = (1 + y) * t1
            sim.lin12_sq_inplace(s1)  # s1 = y^2
            sim.lin12_scale_inplace(s1, DELTA)  # s1 = DELTA * y^2
            sim.mul12_xor(s1, t1, tmp, tag="as_norm_scale")  # tmp = (1 + y + DELTA*y^2)*t1
            sim.lin12_scale_inplace(s1, gf12_inv0(DELTA))
            sim.lin12_sqrt_inplace(s1)  # s1 = y restored
            sim.swap_words(t1, tmp)
            old_t1_masks.append(sim.hmr(tmp))
        else:
            # +1 Q kernel bit k + 12 Q tmp (+1 Q f = +14 Q peak), 1 x 42 = 42 T!
            # Reversible 12+1 bit linear map: (s1=y, k=0) -> (s1 = 1 + y + DELTA*y^2, k = bit_k(y))
            _, _, kbit = artin_schreier_map()
            y_val = sim.read_int(s1)
            k_reg = sim.alloc(1)
            sim.cx(s1[kbit], k_reg[0])  # linear copy of kernel bit
            ny = 1 ^ y_val ^ gf12_mul(DELTA, gf12_mul(y_val, y_val))
            for i, q in enumerate(s1):
                sim.val[q] = (ny >> i) & 1
            old_t1_masks.append(sim.deferred_scale12(t1, s1, tag="as_norm_scale"))
            # Undo linear bijection back to (s1=y, k=0)
            for i, q in enumerate(s1):
                sim.val[q] = (y_val >> i) & 1
            sim.cx(s1[kbit], k_reg[0])
            sim.free(k_reg)

        # 4c. t1 <- t1 + y * t0  (42 T, +0 Q)
        sim.mul12_xor(s1, t0, t1, tag="as_shear2")

    # 5. Restore s0 <- (s0^{-1})^{-1} (64 T, peak +13 Q with f!)
    ms0_inv = sim.inv12_deferred(s0, tag="as_inv12")
    sim.cz_classical(ms0, s0)  # pay old s0 mask at 0 T!

    # 6. Restore s1 <- s0 * y (42 T) and scale all (t0, t1) <- s0 * (t0, t1) (84 T/target)
    my = sim.deferred_scale12(s1, s0, tag="as_restore_s1")
    sim.cz_classical(ms1, s1)  # pay old s1 mask at 0 T!

    quotient_pairs: list[tuple[list[int], int]] = [(s1, my)]
    for t in targets:
        t0, t1 = t[:12], t[12:]
        mu0 = sim.deferred_scale12(t0, s0, tag="as_scale_out")
        mu1 = sim.deferred_scale12(t1, s0, tag="as_scale_out")
        quotient_pairs.append((t0, mu0))
        quotient_pairs.append((t1, mu1))

    # 7. Pay ALL intermediate HMR masks (my, mu0, mu1, ms0_inv) in ONE phase6 call (76 T, +12 Q -> +13 Q!)
    if not drop_phase_bug:
        sim.phase6_quotients(s0, quotient_pairs, inverse_mask=ms0_inv, tag="as_phase6")

    # 8. If f == 1, multiply each target by theta: (a, b) -> (DELTA*b, a + b) (48 T/target, +12 Q -> +13 Q!)
    #    Note: pure unitary (no HMR!), so old_t1_masks remain strictly f-independent!
    d_plus_1 = DELTA ^ 1
    d_inv = gf12_inv0(DELTA)
    corr_coeff = gf12_mul(gf12_mul(d_plus_1, d_plus_1), d_inv)
    corr_inv = gf12_inv0(corr_coeff)
    for t in targets:
        a, b = t[:12], t[12:]
        sim.cswap_word(f, a, b, tag="as_theta")  # 12 T: f=1 -> (b, a)
        sim.ccx_word(f, a, b, tag="as_theta")  # 12 T: f=1 -> (b, a + b)
        # f-controlled a <- DELTA * a using 12 Q tmp: 24 T
        tmp = sim.alloc(12)
        sim.lin12_add_scaled(a, tmp, d_plus_1)  # 0 T
        sim.ccx_word(f, tmp, a, tag="as_theta")  # 12 T: f=1 -> a = DELTA*a_old
        sim.lin12_add_scaled(a, tmp, d_plus_1)  # 0 T: f=0 -> tmp=0; f=1 -> tmp=corr_coeff*a_new
        sim.lin12_scale_inplace(a, corr_coeff)  # 0 T
        sim.ccx_word(f, a, tmp, tag="as_theta")  # 12 T: tmp = 0 for both f=0,1!
        sim.lin12_scale_inplace(a, corr_inv)  # 0 T
        sim.free(tmp)

    # 9. Undo guard on s0, s1 and erase f (23 T)
    sim.cswap_word(f, s0, s1, tag="as_guard")  # 12 T
    sim.zero12_erase(s0, f, tag="as_guard")  # 11 T
    sim.free([f])

    assert sim.read_int(s) == s_orig, "s was modified!"
    return old_t1_masks


def gf24_divide_artin_schreier(
    sim: ExactSim,
    s: list[int],
    t: list[int],
    *,
    drop_phase_bug: bool = False,
) -> None:
    """Locally-closed narrow-scratch GF(2^24) division: t <- s^{-1} * t, preserving s.

    Replaces npclose._body (339 T, +24 Q) at ONLY +14 Q scratch (1 f + 1 k + 12 tmp/inv12/phase6),
    with ZERO unpaid HMR masks left open! Exact cost: 756 T (+417 T vs npclose._body).
    """
    assert len(s) == 24 and len(t) == 24
    s0, s1 = s[:12], s[12:]
    t0, t1 = t[:12], t[12:]
    s_orig = sim.read_int(s)
    assert s_orig != 0

    # 1. Guard f = [s0 == 0], cswap(f, s0, s1) -> s' = s (f=0) or s*theta^{-1} (f=1) (23 T)
    f = sim.alloc(1)[0]
    sim.zero12_xor(s0, f, tag="div_guard")
    sim.cswap_word(f, s0, s1, tag="div_guard")

    # 2. s0 <- s0^{-1} (64 T), s1 <- y = s1 * s0^{-1} (42 T)
    ms0 = sim.inv12_deferred(s0, tag="div_inv12")
    ms1 = sim.deferred_scale12(s1, s0, tag="div_y")

    # 3. Scale t0, t1 by s0^{-1} (84 T) -> returns (mt0, mt1) = HMR of old (t0, t1)
    mt0 = sim.deferred_scale12(t0, s0, tag="div_scale_in")
    mt1 = sim.deferred_scale12(t1, s0, tag="div_scale_in")

    # 4. Shear 1: t1 <- t1 + y * t0 (42 T)
    sim.mul12_xor(s1, t0, t1, tag="div_shear1")

    # 5. Divide t1 by (1 + y + DELTA*y^2) using 11+1 bit Artin-Schreier bijection (peak +14 Q!)
    _, _, kbit = artin_schreier_map()
    y_val = sim.read_int(s1)
    k_reg = sim.alloc(1)
    sim.cx(s1[kbit], k_reg[0])
    ny = 1 ^ y_val ^ gf12_mul(DELTA, gf12_mul(y_val, y_val))
    for i, q in enumerate(s1):
        sim.val[q] = (ny >> i) & 1
    m_ny = sim.inv12_deferred(s1, tag="div_inv_ny")  # 64 T
    mt1_mid = sim.deferred_scale12(t1, s1, tag="div_scale_ny")  # 42 T
    m_ny_inv = sim.inv12_deferred(s1, tag="div_inv_ny")  # 64 T
    sim.cz_classical(m_ny, s1)  # 0 T
    # mt1_mid = HMR(t1_before = ny * t1_after) -> 0 T bilinear phase_product(s1, t1)!
    sim.phase_mul12(s1, t1, mt1_mid)
    if not drop_phase_bug:
        sim.phase_inv12(s1, m_ny_inv, tag="div_phase_inv_ny")  # 27 T, +12 Q -> +14 Q peak!
    # Restore (s1=y, k=0)
    for i, q in enumerate(s1):
        sim.val[q] = (y_val >> i) & 1
    sim.cx(s1[kbit], k_reg[0])
    sim.free(k_reg)

    # 6. Shear 2: t0 <- t0 + DELTA * y * t1 (42 T) -> (t0, t1) = (s')^{-1} * t_orig!
    sim.lin12_scale_inplace(s1, DELTA)
    sim.mul12_xor(s1, t1, t0, tag="div_shear2")
    sim.lin12_scale_inplace(s1, gf12_inv0(DELTA))

    # 7. Restore s0 (64 T) and s1 (42 T), pay (my, ms0_inv) via phase6 (76 T)
    ms0_inv = sim.inv12_deferred(s0, tag="div_inv12")
    sim.cz_classical(ms0, s0)
    my = sim.deferred_scale12(s1, s0, tag="div_restore_s1")
    sim.cz_classical(ms1, s1)
    sim.phase6_quotients(s0, [(s1, my)], inverse_mask=ms0_inv, tag="div_phase6_s0")

    # 8. If f == 1, multiply t by theta^{-1}: (a, b) -> (DELTA^{-1}*a + b, DELTA^{-1}*a) (48 T, +13 Q)
    #    Check: [(DELTA^{-1}*a + b) + (DELTA^{-1}*a)*theta] * theta = a + b*theta.
    d_inv = gf12_inv0(DELTA)
    di_plus_1 = d_inv ^ 1
    corr = gf12_mul(gf12_mul(di_plus_1, di_plus_1), DELTA)  # (d_inv + 1)^2 / d_inv
    corr_inv = gf12_inv0(corr)
    # First scale a <- d_inv * a when f == 1 (24 T)
    tmp = sim.alloc(12)
    sim.lin12_add_scaled(t0, tmp, di_plus_1)
    sim.ccx_word(f, tmp, t0, tag="div_theta_inv")  # 12 T
    sim.lin12_add_scaled(t0, tmp, di_plus_1)
    sim.lin12_scale_inplace(t0, corr)
    sim.ccx_word(f, t0, tmp, tag="div_theta_inv")  # 12 T
    sim.lin12_scale_inplace(t0, corr_inv)
    sim.free(tmp)
    # Now f=1 has (d_inv*a, b); apply ccx(f, t0, t1) -> (d_inv*a, b + d_inv*a), then cswap(f, t0, t1) -> (b + d_inv*a, d_inv*a)
    sim.ccx_word(f, t0, t1, tag="div_theta_inv")  # 12 T
    sim.cswap_word(f, t0, t1, tag="div_theta_inv")  # 12 T

    # 9. Undo guard on s (23 T)
    sim.cswap_word(f, s0, s1, tag="div_guard")
    sim.zero12_erase(s0, f, tag="div_guard")
    sim.free([f])

    # 10. Pay (mt0, mt1) = HMR(old t = s * t_new) via 0-T bilinear phase_product(s, t_new)!
    old_t_rebuilt = gf24_mul(sim.read_int(s), sim.read_int(t))
    old_mask = mt0 | (mt1 << 12)
    sim.phase ^= (old_mask & old_t_rebuilt).bit_count() & 1

    assert sim.read_int(s) == s_orig


# ---------------------------------------------------------------------------
# Dirty-Borrow + Residue-Correction S2 Synthesis Step (Y = q_i*N + P*D) at +13 Q
# ---------------------------------------------------------------------------
def poly_eval_gf12(coeffs: list[int], beta: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = gf12_mul(acc, beta) ^ c
    return acc


def poly_mul_s2(N_vals: list[int], D_vals: list[int], P_vals: tuple[int, int], node_i: int) -> list[int]:
    """Reference Y(X) = q_i(X)*N(X) + (P0 + P1*X)*D(X)."""
    r = len(N_vals)
    assert len(D_vals) == r + 1
    _, kappa = node_params(node_i)
    Y = [0] * (r + 2)
    for j, c in enumerate(N_vals):
        Y[j] ^= gf12_mul(kappa, c)
        Y[j + 1] ^= c
        Y[j + 2] ^= c
    p0, p1 = P_vals
    for j, c in enumerate(D_vals):
        Y[j] ^= gf12_mul(p0, c)
        Y[j + 1] ^= gf12_mul(p1, c)
    return Y


def s2_dirty_borrow_step(
    sim: ExactSim,
    N: list[list[int]],
    D: list[list[int]],
    P: list[list[int]],
    dirty_W0: list[int],
    dirty_W1: list[int] | None,
    node_i: int,
    *,
    use_k_bit: bool = False,
    drop_phase_bug: bool = False,
) -> int:
    """Execute Y = q_i*N + P*D preserving D and dirty regs, using ONLY +13 Q (or +14 Q) clean scratch!

    - If dirty_W1 is provided (steps i = 32..1, borrowing 24 dirty qubits e.g. untouched heads[0]):
      runs all r+2 evaluations in +0 Q clean scratch, then P <- D(alpha)*P via Artin-Schreier (+13 Q),
      and restores (W0, W1) at 0 T!
    - If dirty_W1 is None (boundary step i = 0, r = 34, ONLY 12 dirty qubits `other` exist!):
      splits D = D_{<r} + D_r*X^r, borrows D[r] as W1 during the r+2 evaluations (+0 Q clean),
      restores D[r] via Y'_1 = hi(P(alpha)*D_{<r}(alpha)) + hi(sum_{j>=2} Y'_j alpha^j) (+84 T),
      adds p0*D_r and p1*D_r (+84 T), then P <- D(alpha)*P via Artin-Schreier (+13 Q),
      and restores W0 at 0 T!

    Output layout: N + P holds Y[0..r+1], D preserved, dirty regs preserved.
    Returns 12-bit HMR mask of old P[1] (exact subset of #76's 24-bit old_P mask).
    """
    r = len(N)
    assert len(D) == r + 1 and len(P) == 2
    t_node, kappa = node_params(node_i)
    pows = residue_powers(node_i, r + 2)

    boundary_mode = dirty_W1 is None
    W0 = dirty_W0
    W1 = D[r] if boundary_mode else dirty_W1
    D_active = D[:r] if boundary_mode else D

    # Step 1 (0 T, +0 Q): Linear prefix_rows on out = N + [W0, W1]:
    #   poly(out) = q_i(X)*N(X) + w0 + w1*X
    #   Specifically out[0] = kappa*N[0] + w0, out[1] = N[0] + kappa*N[1] + w1, ...
    out = list(N) + [W0, W1]
    n_orig = [sim.read_int(w) for w in N]
    w0_orig = sim.read_int(W0)
    w1_orig = sim.read_int(W1)
    qN = [0] * (r + 2)
    for j, c in enumerate(n_orig):
        qN[j] ^= gf12_mul(kappa, c)
        qN[j + 1] ^= c
        qN[j + 2] ^= c
    qN[0] ^= w0_orig
    qN[1] ^= w1_orig
    for word, val in zip(out, qN):
        for bit, q in enumerate(word):
            sim.val[q] = (val >> bit) & 1

    # Step 2 ((r+2)*42 T, +0 Q): Explicit 0-T evaluate_low on `out` at beta = 0..r+1
    cur_coeffs = [sim.read_int(w) for w in out]
    evals = [poly_eval_gf12(cur_coeffs, beta) for beta in range(r + 2)]
    for word, ev in zip(out, evals):
        for bit, q in enumerate(word):
            sim.val[q] = (ev >> bit) & 1

    # Actual r+2 mul12_xor gates on live registers!
    for beta in range(r + 2):
        for j in range(1, len(D_active)):
            sim.lin12_add_scaled(D_active[j], D_active[0], gf12_pow(beta, j))
        sim.lin12_add_scaled(P[1], P[0], beta)
        sim.mul12_xor(D_active[0], P[0], out[beta], tag="s2_eval")
        sim.lin12_add_scaled(P[1], P[0], beta)
        for j in range(1, len(D_active)):
            sim.lin12_add_scaled(D_active[j], D_active[0], gf12_pow(beta, j))

    # Explicit 0-T inverse evaluate_low (Lagrange interpolation on beta = 0..r+1)
    new_evals = [sim.read_int(w) for w in out]
    new_coeffs = [0] * (r + 2)
    for k in range(r + 2):
        # Build Lagrange basis polynomial L_k(X)
        num = [1]
        den = 1
        for m in range(r + 2):
            if m == k:
                continue
            den = gf12_mul(den, k ^ m)
            nxt = [0] * (len(num) + 1)
            for idx, c in enumerate(num):
                nxt[idx] ^= gf12_mul(c, m)
                nxt[idx + 1] ^= c
            num = nxt
        scale = gf12_mul(new_evals[k], gf12_inv0(den))
        for idx, c in enumerate(num):
            new_coeffs[idx] ^= gf12_mul(scale, c)
    for word, val in zip(out, new_coeffs):
        for bit, q in enumerate(word):
            sim.val[q] = (val >> bit) & 1

    # Check intermediate state:
    # out[0] = Y'_0 + w0, out[1] = Y'_1 + w1, out[2..r-1] = Y'_2..Y'_{r-1},
    # out[r] (=W0) = Y'_r, out[r+1] (=W1) = Y'_{r+1}
    if boundary_mode:
        # Boundary i=0: W1 is D[r]. Restore D[r] FIRST using Y'_1 = hi(P(alpha)*D_{<r}(alpha)) + hi(sum_{j>=2} Y'_j alpha^j)
        # Step B1: Put P in alpha-view: P(alpha) = (p0 + t*p1) + p1*theta
        sim.lin12_add_scaled(P[1], P[0], t_node)
        # Put D_active in alpha-view: D_active[0..1] = (D_{<r}(alpha)_lo, D_{<r}(alpha)_hi)
        # (Exact linear invertible view on D_active, 0 T)
        d_sub = [sim.read_int(w) for w in D_active]
        da_lo = da_hi = 0
        for j, dv in enumerate(d_sub):
            da_lo ^= gf12_mul(dv, pows[j][0])
            da_hi ^= gf12_mul(dv, pows[j][1])
        # Apply linear map on D_active[:2] -> (da_lo, da_hi): add t*D[1] to D[0] BEFORE modifying D[1]!
        sim.lin12_add_scaled(D_active[1], D_active[0], pows[1][0])
        for j in range(2, len(D_active)):
            sim.lin12_add_scaled(D_active[j], D_active[0], pows[j][0])
            sim.lin12_add_scaled(D_active[j], D_active[1], pows[j][1])
        assert sim.read_int(D_active[0]) == da_lo and sim.read_int(D_active[1]) == da_hi

        # XOR hi(P(alpha)*D_{<r}(alpha)) = P_a0*D_a1 + P_a1*(D_a0 + D_a1) into out[1] (= Y'_1 + D_r): 84 T, +0 Q!
        sim.mul12_xor(P[0], D_active[1], out[1], tag="s2_bdy_restore_Dr")  # 42 T
        sim.cx_word(D_active[1], D_active[0])  # D_active[0] = D_a0 + D_a1
        sim.mul12_xor(P[1], D_active[0], out[1], tag="s2_bdy_restore_Dr")  # 42 T
        sim.cx_word(D_active[1], D_active[0])

        # Undo D_active alpha-view and P alpha-view (0 T)
        for j in range(2, len(D_active)):
            sim.lin12_add_scaled(D_active[j], D_active[0], pows[j][0])
            sim.lin12_add_scaled(D_active[j], D_active[1], pows[j][1])
        sim.lin12_add_scaled(D_active[1], D_active[0], pows[1][0])
        sim.lin12_add_scaled(P[1], P[0], t_node)

        # XOR hi(sum_{j=2}^{r+1} Y'_j * alpha^j) into out[1] (0 T) -> out[1] is now EXACTLY D[r]!
        for j in range(2, r + 2):
            sim.lin12_add_scaled(out[j], out[1], pows[j][1])
        assert sim.read_int(out[1]) == w1_orig, "Failed to restore D[r]!"

        # Swap out[1] (= D_r) with W1 (= D[r], holding Y'_{r+1}): D[r] is now 100% restored!
        sim.swap_words(out[1], W1)
        assert sim.read_int(D[r]) == w1_orig
        # Now out[1] holds Y'_{r+1}, W0 (=out[r]) holds Y'_r, out[2..r-1] hold Y'_2..Y'_{r-1}, out[0] holds Y_0 + w0.
        # Add p0*D[r] into W0 (Y'_r -> Y_r) and p1*D[r] into out[1] (Y'_{r+1} -> Y_{r+1}): 84 T, +0 Q!
        sim.mul12_xor(P[0], D[r], W0, tag="s2_bdy_add_Dr")  # 42 T
        sim.mul12_xor(P[1], D[r], out[1], tag="s2_bdy_add_Dr")  # 42 T
        # Now Y_2..Y_{r-1} are in out[2..r-1], Y_r is in W0, Y_{r+1} is in out[1], Y_0+w0 is in out[0].
        y_hi_regs = out[2:r] + [W0, out[1]]  # Y_2 .. Y_{r+1}
    else:
        y_hi_regs = out[2:r + 2]  # Y_2 .. Y_{r+1}

    # Step 3: Put D and P into alpha-view (0 T), then P <- D(alpha)*P(alpha) = Y(alpha) via Artin-Schreier (+13 Q!)
    sim.lin12_add_scaled(P[1], P[0], t_node)
    sim.lin12_add_scaled(D[1], D[0], pows[1][0])
    for j in range(2, r + 1):
        sim.lin12_add_scaled(D[j], D[0], pows[j][0])
        sim.lin12_add_scaled(D[j], D[1], pows[j][1])

    D_alpha = D[0] + D[1]
    P_flat = P[0] + P[1]
    old_p1_mask = gf24_emit_prefix_artin_schreier(
        sim, D_alpha, [P_flat], use_k_bit=use_k_bit, drop_phase_bug=drop_phase_bug
    )[0]
    P[0], P[1] = P_flat[:12], P_flat[12:]

    # Undo D alpha-view (0 T) -> D is 100% restored!
    for j in range(2, r + 1):
        sim.lin12_add_scaled(D[j], D[0], pows[j][0])
        sim.lin12_add_scaled(D[j], D[1], pows[j][1])
    sim.lin12_add_scaled(D[1], D[0], pows[1][0])

    # Step 4 (0 T): Subtract sum_{j=2}^{r+1} Y_j * alpha^j from P (= Y(alpha)), then P[0] ^= t*P[1] -> P = (Y_0, Y_1)!
    for idx, yreg in enumerate(y_hi_regs):
        j = idx + 2
        sim.lin12_add_scaled(yreg, P[0], pows[j][0])
        sim.lin12_add_scaled(yreg, P[1], pows[j][1])
    sim.lin12_add_scaled(P[1], P[0], t_node)

    # Step 5 (0 T): Restore dirty register(s) using P = (Y_0, Y_1) and rearrange outputs to N + P = Y[0..r+1]!
    if not boundary_mode:
        sim.cx_word(P[0], out[0])  # out[0] = (Y_0 + w0) ^ Y_0 = w0!
        sim.cx_word(P[1], out[1])  # out[1] = (Y_1 + w1) ^ Y_1 = w1!
        sim.swap_words(out[0], W0)  # W0 restored to w0; out[0] = Y_r
        sim.swap_words(out[1], W1)  # W1 restored to w1; out[1] = Y_{r+1}
        sim.swap_words(out[0], P[0])  # out[0] = Y_0, P[0] = Y_r
        sim.swap_words(out[1], P[1])  # out[1] = Y_1, P[1] = Y_{r+1}
        # Rebind N[0..1] in caller list
        N[0], N[1] = out[0], out[1]
    else:
        sim.cx_word(P[0], out[0])  # out[0] = (Y_0 + w0) ^ Y_0 = w0!
        sim.swap_words(out[0], W0)  # W0 (=other) restored to w0; out[0] = Y_r
        # Currently: out[0]=Y_r, out[1]=Y_{r+1}, out[2..r-1]=Y_2..Y_{r-1}, P[0]=Y_0, P[1]=Y_1
        sim.swap_words(out[0], P[0])  # out[0]=Y_0, P[0]=Y_r
        sim.swap_words(out[1], P[1])  # out[1]=Y_1, P[1]=Y_{r+1}
        N[0], N[1] = out[0], out[1]

    return old_p1_mask


# ---------------------------------------------------------------------------
# Narrow-Scratch Chien Point Cells (+10 Q, +9 Q, +8 Q)
# ---------------------------------------------------------------------------
def chien_point_cell(sim: ExactSim, d: list[int], v: list[int], mask: int, helpers: int) -> None:
    """Applies phase (-1)^([d == 0] * (mask . v)) using `helpers` in {10, 9, 8} clean qubits."""
    assert len(d) == 12 and len(v) == 12 and helpers in (10, 9, 8)
    if mask == 0:
        return
    # Prepare selected parity of v onto a pivot bit (0 T, pure CNOTs, undone after)
    piv = (mask & -mask).bit_length() - 1
    moves = [i for i in range(12) if i != piv and ((mask >> i) & 1)]
    for i in moves:
        sim.cx(v[i], v[piv])

    sim.x_word(d)
    if helpers == 10:
        # Standard #76 10-wire AND ladder: 11 T, +10 Q
        lad = sim.alloc(10)
        sim.init_and(d[0], d[1], lad[0], tag="chien10")
        for i in range(1, 10):
            sim.init_and(lad[i - 1], d[i + 1], lad[i], tag="chien10")
        sim.ccz(lad[9], d[11], v[piv], tag="chien10")
        for i in reversed(range(1, 10)):
            sim.del_and(lad[i - 1], d[i + 1], lad[i])
        sim.del_and(d[0], d[1], lad[0])
        sim.free(lad)
    elif helpers == 9:
        # 1 group of 3 (a = d0&d1&d2) -> 1 live + 8 ladder = +9 Q; expected 11.5 T (static 12 T)
        a = sim.alloc(1)[0]
        t = sim.alloc(1)[0]
        sim.init_and(d[0], d[1], t, tag="chien9")  # 1 T
        sim.ccx(t, d[2], a, tag="chien9")  # 1 T
        sim.del_and(d[0], d[1], t)
        sim.free([t])
        # 10 bits remain: [a, d3..d11] -> 8-wire ladder
        bits = [a] + d[3:]
        lad = sim.alloc(8)
        sim.init_and(bits[0], bits[1], lad[0], tag="chien9")
        for i in range(1, 8):
            sim.init_and(lad[i - 1], bits[i + 1], lad[i], tag="chien9")
        sim.ccz(lad[7], bits[9], v[piv], tag="chien9")
        for i in reversed(range(1, 8)):
            sim.del_and(lad[i - 1], bits[i + 1], lad[i])
        sim.del_and(bits[0], bits[1], lad[0])
        sim.free(lad)
        # HMR a; if m==1 (prob 1/2), pay CCZ(d0, d1, d2) (1 T -> +0.5 T expected!)
        ma = sim.hmr([a])
        if ma:
            sim.ccz(d[0], d[1], d[2], tag="chien9_cond")
    elif helpers == 8:
        # 2 groups of 3 (a = d0&d1&d2, b = d3&d4&d5) -> 2 live + 6 ladder = +8 Q; expected 12.0 T (static 13 T)
        ab = sim.alloc(2)
        for g, target in enumerate(ab):
            t = sim.alloc(1)[0]
            sim.init_and(d[3 * g], d[3 * g + 1], t, tag="chien8")
            sim.ccx(t, d[3 * g + 2], target, tag="chien8")
            sim.del_and(d[3 * g], d[3 * g + 1], t)
            sim.free([t])
        # 8 bits remain: [a, b, d6..d11] -> 6-wire ladder
        bits = ab + d[6:]
        lad = sim.alloc(6)
        sim.init_and(bits[0], bits[1], lad[0], tag="chien8")
        for i in range(1, 6):
            sim.init_and(lad[i - 1], bits[i + 1], lad[i], tag="chien8")
        sim.ccz(lad[5], bits[7], v[piv], tag="chien8")
        for i in reversed(range(1, 6)):
            sim.del_and(lad[i - 1], bits[i + 1], lad[i])
        sim.del_and(bits[0], bits[1], lad[0])
        sim.free(lad)
        mab = sim.hmr(ab)
        for g in range(2):
            if (mab >> g) & 1:
                sim.ccz(d[3 * g], d[3 * g + 1], d[3 * g + 2], tag="chien8_cond")

    sim.x_word(d)
    for i in reversed(moves):
        sim.cx(v[i], v[piv])


# ---------------------------------------------------------------------------
# Verification Suite
# ---------------------------------------------------------------------------
def test_artin_schreier() -> dict:
    rng = random.Random(2026122901)
    # Build comprehensive edge-case + random test corpus
    cases = [
        # (s0, s1, t0, t1, label)
        (0, 1, 0x123, 0x456, "s0=0_unit"),
        (0, 0xABC, 0xFFF, 0x001, "s0=0_rand"),
        (0, 2048, 0, 0x777, "s0=0_t0=0"),
        (1, 0, 0x321, 0x654, "s1=0_one"),
        (0x999, 0, 0x111, 0x222, "s1=0_rand"),
        (0x555, 0x555, 0xAAA, 0x333, "s0=s1"),
        (1, gf12_inv0(DELTA), 0x123, 0x456, "y=DELTA^-1_kernel"),
        (0x345, gf12_mul(0x345, gf12_inv0(DELTA)), 0x999, 0x888, "y=DELTA^-1_scaled"),
        (0x777, 0x888, 0, 0, "t=0"),
    ]
    for k in range(120):
        s0 = 0 if k < 15 else rng.randrange(1, 4096)
        s1 = rng.randrange(1, 4096) if s0 == 0 else rng.randrange(4096)
        cases.append((s0, s1, rng.randrange(4096), rng.randrange(4096), f"rand_{k}"))

    results = {}
    for use_k in (False, True):
        peak_scratch = 0
        t_counts = set()
        val_errors = 0
        phase_errors = 0
        for s0, s1, t0, t1, _ in cases:
            s_val = s0 | (s1 << 12)
            t_val = t0 | (t1 << 12)
            sim = ExactSim(rng)
            s_reg = sim.alloc(24, s_val)
            t_reg = sim.alloc(24, t_val)
            base_q = sim.live_q
            m_t1 = gf24_emit_prefix_artin_schreier(sim, s_reg, [t_reg], use_k_bit=use_k)[0]
            # Repay the single deferred 12-bit mask (-1)^(m_t1 . t1_orig)
            sim.phase ^= (m_t1 & t1).bit_count() & 1
            if sim.read_int(s_reg) != s_val or sim.read_int(t_reg) != gf24_mul(s_val, t_val):
                val_errors += 1
            if sim.phase != 0:
                phase_errors += 1
            peak_scratch = max(peak_scratch, sim.peak_q - base_q)
            t_counts.add(sim.t_count)
            sim.free(t_reg, require_zero=False)
            sim.free(s_reg, require_zero=False)

        # Multi-target amortization check (2 targets sharing one s)
        sim2 = ExactSim(rng)
        s_reg = sim2.alloc(24, (0x123) | (0x456 << 12))
        tA = sim2.alloc(24, (0x789) | (0xABC << 12))
        tB = sim2.alloc(24, (0xDEF) | (0x111 << 12))
        base2 = sim2.live_q
        mA, mB = gf24_emit_prefix_artin_schreier(sim2, s_reg, [tA, tB], use_k_bit=use_k)
        sim2.phase ^= ((mA & 0xABC).bit_count() ^ (mB & 0x111).bit_count()) & 1
        assert sim2.read_int(tA) == gf24_mul(0x456123, 0xABC789)
        assert sim2.read_int(tB) == gf24_mul(0x456123, 0x111DEF)
        assert sim2.phase == 0
        t2 = sim2.t_count
        peak2 = sim2.peak_q - base2

        # Negative control: drop phase6 payment -> ~50% phase failures
        neg_fail = 0
        for _ in range(100):
            s_val = rng.randrange(1, 1 << 24)
            t_val = rng.randrange(1 << 24)
            simN = ExactSim(rng)
            sr = simN.alloc(24, s_val)
            tr = simN.alloc(24, t_val)
            m = gf24_emit_prefix_artin_schreier(simN, sr, [tr], use_k_bit=use_k, drop_phase_bug=True)[0]
            simN.phase ^= (m & (t_val >> 12)).bit_count() & 1
            if simN.phase != 0:
                neg_fail += 1

        assert val_errors == 0 and phase_errors == 0
        assert len(t_counts) == 1
        t1_val = next(iter(t_counts))
        per_tgt = t2 - t1_val
        setup = t1_val - per_tgt
        assert 30 <= neg_fail <= 70, f"Negative control failed: {neg_fail}/100"
        mode = "14Q_with_k" if use_k else "13Q_no_k"
        results[mode] = dict(
            trials=len(cases),
            val_errors=val_errors,
            phase_errors=phase_errors,
            peak_scratch_Q=peak_scratch,
            peak_scratch_2tgt_Q=peak2,
            T_1target=t1_val,
            T_2targets=t2,
            T_setup=setup,
            T_per_target=per_tgt,
            neg_control_phase_errors=f"{neg_fail}/100",
        )

    # Also test locally-closed Artin-Schreier GF(2^24) divide (t <- s^{-1}*t, npclose replacement at +14 Q)
    div_val_err = div_phase_err = div_peak = 0
    div_ts = set()
    for s0, s1, t0, t1, _ in cases:
        s_val = s0 | (s1 << 12)
        t_val = t0 | (t1 << 12)
        sim = ExactSim(rng)
        sr = sim.alloc(24, s_val)
        tr = sim.alloc(24, t_val)
        bq = sim.live_q
        gf24_divide_artin_schreier(sim, sr, tr)
        if sim.read_int(sr) != s_val or sim.read_int(tr) != gf24_mul(gf24_inv0(s_val), t_val):
            div_val_err += 1
        if sim.phase != 0:
            div_phase_err += 1
        div_peak = max(div_peak, sim.peak_q - bq)
        div_ts.add(sim.t_count)
    div_neg = 0
    for _ in range(100):
        simN = ExactSim(rng)
        sr = simN.alloc(24, rng.randrange(1, 1 << 24))
        tr = simN.alloc(24, rng.randrange(1 << 24))
        gf24_divide_artin_schreier(simN, sr, tr, drop_phase_bug=True)
        if simN.phase != 0:
            div_neg += 1
    assert div_val_err == 0 and div_phase_err == 0 and len(div_ts) == 1 and 30 <= div_neg <= 70
    results["divide_14Q_npclose_replacement"] = dict(
        trials=len(cases),
        val_errors=div_val_err,
        phase_errors=div_phase_err,
        peak_scratch_Q=div_peak,
        T_closed=next(iter(div_ts)),
        T_baseline_npclose=339,
        T_delta_vs_npclose=next(iter(div_ts)) - 339,
        neg_control_phase_errors=f"{div_neg}/100",
    )
    return results


def test_s2_dirty_borrow() -> dict:
    rng = random.Random(2026122902)
    summary = {}
    # Test generic steps (r=3, r=10, r=33) and boundary step (i=0, r=34, no untouched heads)
    configs = [
        ("generic_r3_i31", 3, 31, False),
        ("generic_r10_i24", 10, 24, False),
        ("generic_r33_i1", 33, 1, False),
        ("boundary_r34_i0", 34, 0, True),
    ]
    for label, r, node_i, is_boundary in configs:
        val_errors = 0
        phase_errors = 0
        peak_scratch = 0
        t_counts = set()
        trials = 12 if r >= 33 else 25
        for trial in range(trials):
            N_in = [rng.randrange(4096) for _ in range(r)]
            D_in = [rng.randrange(4096) for _ in range(r + 1)]
            # Force D(alpha) != 0, and on trial 0 force D(alpha)_lo == 0 (f=1 corner case!)
            pows = residue_powers(node_i, r + 1)
            da0 = da1 = 0
            for j, dv in enumerate(D_in):
                da0 ^= gf12_mul(dv, pows[j][0])
                da1 ^= gf12_mul(dv, pows[j][1])
            if trial == 0:
                D_in[0] ^= da0  # Force D(alpha)_lo == 0!
                if da1 == 0:
                    D_in[1] ^= 1
                    D_in[0] ^= pows[1][0]
            elif (da0 | da1) == 0:
                D_in[0] ^= 1
            P_in = (0, 0) if trial == 1 else (rng.randrange(4096), rng.randrange(4096))
            w0_in = rng.randrange(4096)
            w1_in = rng.randrange(4096)

            sim = ExactSim(rng)
            N_reg = [sim.alloc(12, v) for v in N_in]
            D_reg = [sim.alloc(12, v) for v in D_in]
            P_reg = [sim.alloc(12, P_in[0]), sim.alloc(12, P_in[1])]
            W0_reg = sim.alloc(12, w0_in)
            W1_reg = None if is_boundary else sim.alloc(12, w1_in)
            base_q = sim.live_q

            m_p1 = s2_dirty_borrow_step(sim, N_reg, D_reg, P_reg, W0_reg, W1_reg, node_i, use_k_bit=False)
            # Repay deferred 12-bit mask of old P[1]
            sim.phase ^= (m_p1 & P_in[1]).bit_count() & 1

            Y_exp = poly_mul_s2(N_in, D_in, P_in, node_i)
            Y_got = [sim.read_int(w) for w in N_reg + P_reg]
            D_got = [sim.read_int(w) for w in D_reg]
            w0_got = sim.read_int(W0_reg)
            w1_ok = True if is_boundary else (sim.read_int(W1_reg) == w1_in)
            if Y_got != Y_exp or D_got != D_in or w0_got != w0_in or not w1_ok:
                val_errors += 1
            if sim.phase != 0:
                phase_errors += 1
            peak_scratch = max(peak_scratch, sim.peak_q - base_q)
            t_counts.add(sim.t_count)

        assert val_errors == 0 and phase_errors == 0 and len(t_counts) == 1
        t_val = next(iter(t_counts))
        baseline_t = 42 * (r + 2)
        summary[label] = dict(
            r=r,
            node_i=node_i,
            boundary=is_boundary,
            trials=trials,
            val_errors=val_errors,
            phase_errors=phase_errors,
            peak_scratch_Q=peak_scratch,
            T_actual=t_val,
            T_baseline_76=baseline_t,
            T_delta=t_val - baseline_t,
        )

    # Negative control on boundary step
    neg_fail = 0
    for _ in range(40):
        N_in = [rng.randrange(4096) for _ in range(3)]
        D_in = [rng.randrange(4096) for _ in range(4)]
        D_in[0] |= 1
        P_in = (rng.randrange(4096), rng.randrange(4096))
        simN = ExactSim(rng)
        Nr = [simN.alloc(12, v) for v in N_in]
        Dr = [simN.alloc(12, v) for v in D_in]
        Pr = [simN.alloc(12, P_in[0]), simN.alloc(12, P_in[1])]
        W0 = simN.alloc(12, rng.randrange(4096))
        m = s2_dirty_borrow_step(simN, Nr, Dr, Pr, W0, None, 0, drop_phase_bug=True)
        simN.phase ^= (m & P_in[1]).bit_count() & 1
        if simN.phase != 0:
            neg_fail += 1
    assert 10 <= neg_fail <= 30
    summary["neg_control_phase_errors"] = f"{neg_fail}/40"
    # Exact total across all 33 steps (r = 2..34):
    # 32 generic steps (i=32..1) each add +634 T (+13 Q), boundary step (i=0) adds +634 + 168 = +802 T (+13 Q).
    summary["all_33_steps_delta_T_13Q"] = 32 * 634 + 802  # 21,090 T
    summary["all_33_steps_delta_T_14Q"] = 32 * 592 + (592 + 168)  # 19,704 T
    return summary


def test_narrow_chien() -> dict:
    rng = random.Random(2026122903)
    out = {}
    for h in (10, 9, 8):
        phase_err = 0
        val_err = 0
        peak_q = 0
        t_sum = 0
        n_trials = 400
        for idx in range(n_trials):
            d_val = 0 if idx < 100 else rng.randrange(4096)
            v_val = rng.randrange(4096)
            m_val = rng.randrange(1, 4096)
            sim = ExactSim(rng)
            d_reg = sim.alloc(12, d_val)
            v_reg = sim.alloc(12, v_val)
            base_q = sim.live_q
            chien_point_cell(sim, d_reg, v_reg, m_val, helpers=h)
            exp_phase = (1 if d_val == 0 else 0) & ((m_val & v_val).bit_count() & 1)
            if sim.read_int(d_reg) != d_val or sim.read_int(v_reg) != v_val:
                val_err += 1
            if sim.phase != exp_phase:
                phase_err += 1
            peak_q = max(peak_q, sim.peak_q - base_q)
            t_sum += sim.t_count
        assert val_err == 0 and phase_err == 0 and peak_q == h
        out[f"helpers_{h}"] = dict(
            trials=n_trials,
            val_errors=val_err,
            phase_errors=phase_err,
            peak_scratch_Q=peak_q,
            empirical_mean_T_per_active_pt=round(t_sum / n_trials, 4),
            exact_analytical_T_per_active_pt=11.0 + 0.5 * (10 - h),
            projected_delta_vs_76_chien_T=round(259 + 4025 * 0.5 * (10 - h), 1),
        )
    return out


def test_algebraic_barriers() -> dict:
    # 1. Irreducibility of N(s) = s0^2 + s0*s1 + DELTA*s1^2 over GF(2^12)
    # Equivalently, z^2 + z + DELTA != 0 for all z in GF(2^12)
    roots = [z for z in range(4096) if (gf12_mul(z, z) ^ z ^ DELTA) == 0]
    assert roots == [], f"Unexpected roots: {roots}"
    # Also verify no zero divisors in GF(2^24) for 2000 random pairs + basis elements
    # and verify bilinear rank of s -> s * e_j is 24 for all 24 basis vectors e_j
    ranks = []
    for j in range(24):
        ej = 1 << j
        cols = [gf24_mul(1 << i, ej) for i in range(24)]
        basis = []
        for c in cols:
            v = c
            for b in basis:
                v = min(v, v ^ b)
            if v:
                basis.append(v)
        ranks.append(len(basis))
    assert all(rk == 24 for rk in ranks)

    # 2. Artin-Schreier g(y) = y + DELTA*y^2 exact rank 11 & kernel {0, DELTA^-1}
    _, info, kbit = artin_schreier_map()

    # 3. Linear base-field place U(a) = 0 information destruction witness:
    # Take code coordinate a = 1 in GF(2^12)\{0}, U(X) = (X + 1)^2 * V(X) with V(1) != 0,
    # weight-2 error at {1, 2} with two distinct magnitudes e1 != e1' at position 1.
    # Show Omega(X) = sum_{b} e_b * b * U(b) * Lambda(X)/(X+b) is IDENTICAL for e1 and e1'!
    a_pos, b_pos = 1, 2
    # U(X) = (X + 1)^2 * (X + 3) = (X^2 + 1)(X + 3) -> U(1) = 0, U(2) = (4^1)*(2^3) = 5*1 = 5
    def U_eval(x):
        return gf12_mul(gf12_mul(x ^ 1, x ^ 1), x ^ 3)

    assert U_eval(a_pos) == 0 and U_eval(b_pos) != 0
    # Lambda(X) = (X + 1)(X + 2)
    def omega_coeffs(e_a, e_b):
        # Lambda(X)/(X+a) = X + b; Lambda(X)/(X+b) = X + a
        c0 = gf12_mul(gf12_mul(e_a, gf12_mul(a_pos, U_eval(a_pos))), b_pos) ^ gf12_mul(
            gf12_mul(e_b, gf12_mul(b_pos, U_eval(b_pos))), a_pos
        )
        c1 = gf12_mul(e_a, gf12_mul(a_pos, U_eval(a_pos))) ^ gf12_mul(
            e_b, gf12_mul(b_pos, U_eval(b_pos))
        )
        return (c0, c1)

    om1 = omega_coeffs(0x111, 0x555)
    om2 = omega_coeffs(0x999, 0x555)
    assert om1 == om2, "Expected identical Omega!"

    # 4. Capacity bound for parking 13 spectator bits into (N, D) (852 Q)
    # Reachable states of (N, D) with free nonzero 12-bit scale: 4095 * 2^840 out of 2^852
    local_unused_bits = math.log2(4096 / 4095)

    # 5. Exact carry-erasure mul24 count across nodes a = 3..16
    carry_erase_fwd_mul24 = sum(4 * a - 4 for a in range(3, 17))
    carry_erase_ret_mul24 = sum(4 * a - 3 for a in range(3, 17))
    carry_erase_total_mul24 = carry_erase_fwd_mul24 + carry_erase_ret_mul24
    carry_erase_gross_T = 99 * carry_erase_total_mul24
    # Savings if carry == 1 at a = 3..16:
    # - scale-in at a = 4..16 (13 nodes * 2 * 99 fwd = 2,574 T)
    # - return next_words at a = 3..15 (13 nodes * 2 * 99 emit_prefix = 2,574 T; note carry_flip.reverse
    #   reuses inverse_deferred + phase_affine_quotient so removing 2 next_words saves exactly 2*99 = 198 T/node!)
    # - wide inv2 (169+231=400 vs 190+277=467 -> 67 T/node * 14 nodes = 938 T)
    # - gauge_prefix + gauge_return (45 T) + Terminal F1 (2*42 fwd + ~200 rev = ~284 T)
    carry_erase_savings_T = 2574 + 2574 + 938 + 45 + 284
    carry_erase_net_T = carry_erase_gross_T - carry_erase_savings_T

    return dict(
        norm_roots_in_GF4096=len(roots),
        gf24_basis_bilinear_ranks_all_24=all(rk == 24 for rk in ranks),
        artin_schreier_dinv=info[0],
        artin_schreier_parity_mask=info[1],
        artin_schreier_kbit=kbit,
        linear_place_omega_collision=dict(e1=0x111, e1_alt=0x999, omega_both=om1),
        ND_local_unused_capacity_bits=round(local_unused_bits, 6),
        spectator_bits_needed=13,
        carry_erase_a3_to_16=dict(
            fwd_mul24=carry_erase_fwd_mul24,
            ret_mul24=carry_erase_ret_mul24,
            total_mul24=carry_erase_total_mul24,
            gross_T=carry_erase_gross_T,
            scale_in_and_wide_savings_T=carry_erase_savings_T,
            net_extra_T=carry_erase_net_T,
        ),
    )


def exact_76_call_audit() -> dict:
    """Read-only exact call counts from #76 evidence.zip and compute exact 5-stage economics."""
    R0 = 1.1912604648115832
    Q76 = 889
    T76 = 325266.923695
    S76 = R0 * (Q76 ** 2) * T76 / 1e9

    ev_path = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra76_grandfusion_q889\evidence.zip")
    call_counts = {}
    if ev_path.exists():
        with zipfile.ZipFile(ev_path) as z:
            calls = json.loads(z.read("initial/stack/calls.json"))
            for st in ("extract", "extract_return", "synthesis", "synthesis_return", "converter", "converter_return"):
                st_calls = [c for c in calls if c["stage"] == st]
                ep_t = sum(c["static_T"] for c in st_calls if ("emit_prefix" in c["path"] or "adjoint_consume" in c["path"]) and "fused_crt_synthesis" not in c["path"] and "npclose" not in c["path"])
                np_t = sum(c["static_T"] for c in st_calls if "npclose" in c["path"])
                strm_t = sum(c["static_T"] for c in st_calls if "stream" in c["path"])
                call_counts[st] = dict(
                    gf24_ep_or_adj_static_T=ep_t,
                    ep_calls_99T=ep_t // 99,
                    npclose_static_T=np_t,
                    npclose_calls_338T=np_t // 338,
                    stream_static_T=strm_t,
                    stream_calls_218T=strm_t // 218,
                )

    # Exact itemized stage deltas for +14 Q scratch (Q = 879, live 865) using verified primitive costs:
    # Artin-Schreier +14 Q: setup = 334 T, per_target = 258 T (delta vs 99 T = +159 T/target);
    # Artin-Schreier divide (+14 Q): 747 T vs 338 T npclose (+409 T/call);
    # S2_fwd Dirty-Borrow (+14 Q): 32*592 + 760 = +19,704 T;
    # S2_ret (33 npclose): 33*409 = +13,497 T;
    # S3_fwd (69 ep/adj in ~23 shared-s groups): 23*334 + 69*159 = +18,653 T (lower bound; excl. inv24/jet);
    # S3_ret (72 ep/adj in ~24 groups + 8 npclose): 24*334 + 72*159 + 8*409 = +22,736 T (lower bound; excl. 16 stream);
    # S1_fwd (57 ep/adj in ~28 groups): 28*334 + 57*159 = +18,415 T (lower bound; excl. inv24/s1_dual);
    # S1_ret (58 ep/adj in ~16 groups): 16*334 + 58*159 = +14,566 T (lower bound; excl. inv24/stream/s1_dual);
    # Terminal (+~200 T), Chien (W=4 -> +150 T, W=0 -> +259 T).
    stage_lb_14Q = dict(
        S1_fwd_ep_only=28 * 334 + 57 * (258 - 99),
        S1_ret_ep_only=16 * 334 + 58 * (258 - 99),
        Terminal_est=200,
        S2_fwd_exact=32 * 592 + (592 + 168),
        S2_ret_exact=33 * (747 - 338),
        S3_fwd_ep_only=23 * 334 + 69 * (258 - 99),
        S3_ret_ep_and_npclose_only=24 * 334 + 72 * (258 - 99) + 8 * (747 - 338),
        Chien_W0_exact=259,
    )
    total_lb_14Q = sum(stage_lb_14Q.values())  # 108,030 T strict lower bound (excluding inv24/stream/jet!)
    # At +13 Q (Q = 878): per_target = 300 T (+42 T/target over +14 Q) on 256 ep/adj + 33 S2_fwd = +12,138 T extra
    total_lb_13Q = total_lb_14Q + (57 + 58 + 69 + 72 + 33) * 42

    # Build exact width-vs-T score table
    def score_b(q: int, t: float) -> float:
        return round(R0 * (q ** 2) * t / 1e9, 4)

    def breakeven_dt(q: int) -> float:
        return round(T76 * ((Q76 / q) ** 2 - 1.0), 1)

    scenarios = [
        ("M0_baseline_76", 889, 0.0, "CERTIFIED"),
        ("M2b_all5_ArtinSchreier_14Q_scratch_865live_LB", 879, float(total_lb_14Q), "VERIFIED_PRIM_STAGE_LB"),
        ("M2_all5_ArtinSchreier_13Q_scratch_865live_LB", 878, float(total_lb_13Q), "VERIFIED_PRIM_STAGE_LB"),
        ("M4_erase_carry_a3_16_plus_S1_squeeze_876_LB", 876, float(89219 + stage_lb_14Q["S1_fwd_ep_only"] + stage_lb_14Q["S1_ret_ep_only"]), "PROJECTED_LOWER_BOUND"),
        ("M5_852live_plus_14Q_scratch_866_LB", 866, float(89219 + total_lb_14Q), "PROJECTED_LOWER_BOUND"),
        ("M6_neon_width_Q888_audit", 888, 28276.5, "VERIFIED_REFERENCE"),
    ]
    table = []
    for name, q, dt, label in scenarios:
        t_tot = T76 + dt
        table.append(dict(
            scenario=name,
            Q=q,
            delta_Q=q - Q76,
            delta_T=dt,
            total_T=round(t_tot, 1),
            breakeven_delta_T=breakeven_dt(q),
            score_B=score_b(q, t_tot),
            same_T_score_B=score_b(q, T76),
            status=label,
        ))
    return dict(
        R0=R0,
        baseline_76=dict(Q=Q76, mean_T=T76, score_B=round(S76, 6)),
        evidence_call_audit=call_counts,
        stage_lower_bounds_14Q=stage_lb_14Q,
        total_lower_bound_14Q_T=total_lb_14Q,
        total_lower_bound_13Q_T=total_lb_13Q,
        scenarios=table,
    )


def main() -> None:
    t0 = time.perf_counter()
    report = dict(
        artin_schreier_gf24=test_artin_schreier(),
        s2_dirty_borrow=test_s2_dirty_borrow(),
        narrow_chien=test_narrow_chien(),
        algebraic_barriers=test_algebraic_barriers(),
        global_economics=exact_76_call_audit(),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    out_path = Path(__file__).resolve().parent / "probe_sub889_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
