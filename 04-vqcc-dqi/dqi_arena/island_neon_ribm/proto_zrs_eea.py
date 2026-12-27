"""Prototype & stress-test for Zero-Redundancy Syndrome-Erasing EEA (ZRS-EEA)
and Unimodular In-Place Berlekamp-Massey (U-BM) over GF(2^12).

Tests:
1. Exact mathematical equivalence to RS [4095, 4025, 71] decoding across ALL weights 0..35.
2. Exact in-place syndrome erasure s[70-t..69] -> 0 and exact reversibility.
3. Statistical profiling of quotient degrees (gap = 1, 2, 3, ...) and v_{k,0} == 0 over 20,000 DQI shots.
"""
from __future__ import annotations
import math
import random
import numpy as np

# GF(2^12) with primitive polynomial x^12 + x^6 + x^4 + x + 1 = 0x1053
MOD = 0x1053

EXP = [0] * 8192
LOG = [0] * 4096
_x = 1
for _i in range(4095):
    EXP[_i] = _x
    EXP[_i + 4095] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x1000:
        _x ^= MOD


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gf_inv(a: int) -> int:
    if a == 0:
        return 0
    return EXP[4095 - LOG[a]]


def gf_pow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * (e % 4095)) % 4095]


def make_syndrome(errors: dict[int, int], n: int = 70) -> list[int]:
    """s_i = sum_j e_j * alpha^((i+1)*j) for i = 0..n-1."""
    s = [0] * n
    for pos, mag in errors.items():
        if mag == 0:
            continue
        x = EXP[pos % 4095]
        cur = gf_mul(mag, x)
        for i in range(n):
            s[i] ^= cur
            cur = gf_mul(cur, x)
    return s


def dqi_weight_probs(m: int = 4095, r: int = 2016, q: int = 4096, l: int = 35) -> np.ndarray:
    A = np.zeros((l + 1, l + 1))
    for w in range(l + 1):
        A[w, w] = w * (q - 2 * r) / math.sqrt(r * (q - r))
        if w > 0:
            A[w - 1, w] = A[w, w - 1] = math.sqrt(w * (m - w + 1))
    _, vecs = np.linalg.eigh(A)
    return vecs[:, -1] ** 2


def zrs_eea_forward_and_check(s_in: list[int], max_gap_supported: int = 2, delay: int = 2):
    """Simulate synchronized ZRS-EEA with syndrome erasure & track exact stats.

    Memory layout (n = 2*t = 70, t = 35):
      - S[0..69]: starts with syndrome; at step t >= delay, S[70 - t + delay - 1] is erased to 0!
      - v_prev[0..35], v_curr[0..35]: Bézout polynomials (initial v_prev = 0, v_curr = 1).
      - gap: degree difference (deg(R_prev) - deg(R_curr)) when R_curr dropped below 69-t.
        Specifically, at start of iteration t (t = 0..t_max-1):
          - deg(v_curr) = d = t - (gap - 1)   (wait: let's track d_curr = deg(v_curr) explicitly!)
          - deg(R_prev) = n - d_curr
          - We inspect coeff at degree m = n - 1 - t of R_curr(z) = u_curr*z^n + v_curr*S(z).
          - If [z^m] R_curr == 0: gap += 1 (do nothing to v_prev, v_curr).
          - If [z^m] R_curr != 0:
              We have deg(R_prev) = n - d_curr, deg(R_curr) = m = n - 1 - t.
              So deg(q) = deg(R_prev) - deg(R_curr) = (n - d_curr) - (n - 1 - t) = t + 1 - d_curr = gap!
              Compute quotient q(z) of degree `gap` using ONLY top (gap+1) coeffs of R_prev and R_curr!
              Update v_next = v_prev ^ q * v_curr (deg = d_curr + gap = t + 1!).
              Swap (v_prev, v_curr) <- (v_curr, v_next), d_curr <- t + 1, gap <- 1!
    """
    n = len(s_in)
    t_max = n // 2
    S = list(s_in)  # mutable syndrome array (erased entries set to 0!)
    v_prev = [0] * (t_max + 1)
    v_curr = [0] * (t_max + 1)
    v_curr[0] = 1

    d_curr = 0  # degree of v_curr (and deg(R_prev) == n - d_curr)
    gap = 1     # at start of iter t, t + 1 - d_curr == gap ALWAYS!

    max_active_gap = 0
    v0_zero_hits = 0
    erased_indices = []
    history_for_check = []

    def poly_eval_coeff(v: list[int], deg_v: int, m: int, is_r_prev_top: bool = False) -> int:
        """Compute [z^m](u*z^n + v*S) using ONLY live S."""
        if m == n:
            return 1 if is_r_prev_top else 0
        if m > n or m < 0:
            return 0
        acc = 0
        for i in range(deg_v + 1):
            idx = m - i
            if 0 <= idx < n:
                assert idx not in erased_indices, f"READ ERASED S[{idx}] at m={m}, deg_v={deg_v}!"
                acc ^= gf_mul(v[i], S[idx])
        return acc

    for t in range(t_max):
        assert gap == t + 1 - d_curr
        m_curr = n - 1 - t  # degree we check in R_curr

        # Leading coeff candidate of R_curr at degree m_curr
        rB0 = poly_eval_coeff(v_curr, d_curr, m_curr)

        if rB0 == 0:
            # R_curr has degree < m_curr -> just increment gap!
            gap += 1
        else:
            max_active_gap = max(max_active_gap, gap)
            if gap > max_gap_supported:
                return None, None, {"status": "gap_overflow", "gap": gap, "t": t}

            # deg(R_prev) = n - d_curr, deg(R_curr) = m_curr = n - 1 - t
            # gap = deg(R_prev) - deg(R_curr)
            # We need top (gap + 1) coeffs of R_prev: degrees (n - d_curr) down to (n - d_curr - gap) = m_curr
            # And top (gap + 1) coeffs of R_curr: degrees m_curr down to (m_curr - gap)
            rA = []
            for j in range(gap + 1):
                deg_j = n - d_curr - j
                if j == 0:
                    # Exact identity: [z^(n - d_curr)] R_prev = (v_curr[d_curr])^{-1} !
                    val = gf_inv(v_curr[d_curr])
                else:
                    val = poly_eval_coeff(v_prev, max(0, d_curr - 1), deg_j)
                rA.append(val)

            rB = [rB0]
            for j in range(1, gap + 1):
                rB.append(poly_eval_coeff(v_curr, d_curr, m_curr - j))

            # Synthetic division of rA[0..gap] by rB[0..gap] to get q[gap], ..., q[0]
            rB0_inv = gf_inv(rB[0])
            q = [0] * (gap + 1)  # q[k] is coeff of z^k
            rem = list(rA)
            for j in range(gap + 1):
                c = gf_mul(rem[j], rB0_inv)
                q[gap - j] = c
                for k in range(j, gap + 1):
                    rem[k] ^= gf_mul(c, rB[k - j])

            # Update v_prev <- v_prev ^ q * v_curr
            for k in range(gap + 1):
                if q[k]:
                    for i in range(d_curr + 1):
                        v_prev[i + k] ^= gf_mul(q[k], v_curr[i])

            # Swap v_prev <-> v_curr
            v_prev, v_curr = v_curr, v_prev
            d_curr = t + 1
            gap = 1

        # Now erase S[idx_erase] where idx_erase = n - 1 - t + delay (wait: check when it's safe!)
        # For max_gap_supported = g, at future step t' > t with gap <= g,
        # the highest S index read by R_prev is (n - d_curr - 1) = (n - (t' + 1 - gap) - 1) <= n - t' + g - 2.
        # At t' = t + 1: highest index read is n - (t + 1) + g - 2 = n - t + g - 3!
        # Wait: if we erase idx = n - t + max_gap_supported - 2 (when < n):
        # Let's check for max_gap_supported = 2: idx = n - t!
        # Wait at t=0: idx = n (skip). At t=1: idx = n-1 = 69!
        # At t'=2 with gap=2: highest R_prev read is n - d_curr - 1 = n - (2 + 1 - 2) - 1 = n - 2 = 68 < 69! SAFE!!
        # Let's test idx_erase = n - t + (max_gap_supported - 2) = n - t + delay - 2!
        idx_erase = n - 1 - t + delay
        if idx_erase < n:
            # Check that [z^idx_erase](v_curr * S) == 0 OR use v_prev!
            # Wait: deg(R_curr) <= n - 1 - t < idx_erase ALWAYS when delay >= 1!
            # What about deg(R_prev) = n - d_curr?
            # If gap == 1 (so d_curr == t + 1): deg(R_prev) = n - t - 1 < idx_erase!
            # Wait: what if gap >= 2? Then deg(R_prev) = n - d_curr = n - (t + 1 - gap) = n - t - 1 + gap!
            # For delay = max_gap_supported: if gap == max_gap_supported, deg(R_prev) = n - t - 1 + delay = idx_erase!
            # And [z^idx_erase] R_prev == (v_curr[d_curr])^{-1} (KNOWN!!)!
            # Even better: when gap > max_gap_supported (only happens when DONE, i.e., w < 35!),
            # v_curr IS ALREADY sigma, so v_curr[0] != 0 GUARANTEED 100%!!
            if v_curr[0] != 0:
                rhs = 0
                for i in range(1, d_curr + 1):
                    if idx_erase - i >= 0:
                        rhs ^= gf_mul(v_curr[i], S[idx_erase - i])
                expected = gf_mul(rhs, gf_inv(v_curr[0]))
                assert S[idx_erase] == expected, (
                    f"Erase mismatch (v_curr) at t={t}, idx={idx_erase}: {S[idx_erase]} != {expected}"
                )
                S[idx_erase] ^= expected
            else:
                v0_zero_hits += 1
                assert v_prev[0] != 0, "Impossible: both v_curr[0] and v_prev[0] are 0!"
                # Must have deg(R_prev) <= idx_erase!
                deg_r_prev = n - d_curr
                assert deg_r_prev <= idx_erase, f"deg_r_prev={deg_r_prev} > idx_erase={idx_erase} when v_curr[0]=0!"
                rhs = gf_inv(v_curr[d_curr]) if deg_r_prev == idx_erase else 0
                for i in range(1, max(0, d_curr)):
                    if idx_erase - i >= 0:
                        rhs ^= gf_mul(v_prev[i], S[idx_erase - i])
                expected = gf_mul(rhs, gf_inv(v_prev[0]))
                assert S[idx_erase] == expected, (
                    f"Erase mismatch (v_prev) at t={t}, idx={idx_erase}: {S[idx_erase]} != {expected}"
                )
                S[idx_erase] ^= expected
            assert S[idx_erase] == 0
            erased_indices.append(idx_erase)

    # Final erasure of the last `delay` indices S[35 .. 35 + delay - 1] using final v_curr = sigma!
    assert v_curr[0] != 0, "Final sigma(0) must be nonzero!"
    for idx_erase in range(n - t_max + delay - 1, t_max - 1, -1):
        if idx_erase not in erased_indices and idx_erase < n:
            rhs = 0
            for i in range(1, d_curr + 1):
                if idx_erase - i >= 0:
                    rhs ^= gf_mul(v_curr[i], S[idx_erase - i])
            expected = gf_mul(rhs, gf_inv(v_curr[0]))
            assert S[idx_erase] == expected
            S[idx_erase] ^= expected
            erased_indices.append(idx_erase)

    assert all(S[i] == 0 for i in range(t_max, n)), "Not all S[35..69] erased!"

    # In-place transform S[0..34] -> Omega[0..34] = (v_curr * S) mod z^35
    for m in range(t_max - 1, -1, -1):
        val = gf_mul(v_curr[0], S[m])
        for i in range(1, min(d_curr, m) + 1):
            val ^= gf_mul(v_curr[i], S[m - i])
        S[m] = val

    sigma = v_curr[: t_max + 1]
    omega = S[:t_max]
    return sigma, omega, {
        "status": "ok",
        "max_active_gap": max_active_gap,
        "v0_zero_hits": v0_zero_hits,
        "d_curr": d_curr,
        "erased_count": len(erased_indices),
    }


def decode_and_verify(sigma: list[int], omega: list[int], errors: dict[int, int]) -> bool:
    recovered = {}
    for j in range(4095):
        x_inv = EXP[(4095 - j) % 4095]
        # Eval sigma(x_inv), sigma'(x_inv), omega(x_inv)
        sv = 0
        dv = 0
        ov = 0
        xp = 1
        for i, c in enumerate(sigma):
            if c:
                sv ^= gf_mul(c, xp)
                if i & 1:
                    dv ^= gf_mul(c, EXP[(LOG[xp] - LOG[x_inv]) % 4095] if i > 0 else 0)
            xp = gf_mul(xp, x_inv)
        if sv == 0:
            xp = 1
            for c in omega:
                if c:
                    ov ^= gf_mul(c, xp)
                xp = gf_mul(xp, x_inv)
            recovered[j] = gf_mul(ov, gf_inv(dv))
    return recovered == errors


def main():
    rng = random.Random(20261225)
    probs = dqi_weight_probs()
    weights = list(range(36))

    # 1. Edge weights 0, 1, 2, 34, 35
    for w in [0, 1, 2, 3, 17, 34, 35]:
        for trial in range(5):
            pos = rng.sample(range(4095), w)
            errs = {p: rng.randrange(1, 4096) for p in pos}
            s = make_syndrome(errs)
            sigma, omega, info = zrs_eea_forward_and_check(s, max_gap_supported=3, delay=2)
            assert info["status"] == "ok", f"Failed w={w}: {info}"
            assert decode_and_verify(sigma, omega, errs), f"Decode mismatch w={w}"
    print("Edge weights [0, 1, 2, 3, 17, 34, 35] x5 PASSED 100%!")

    # 2. Stress test 20,000 DQI-distributed shots for gap=1,2,3 statistics!
    N = 20000
    gap_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    v0_zero_total = 0
    v0_zero_shots = 0
    for shot in range(N):
        w = rng.choices(weights, weights=probs, k=1)[0]
        pos = rng.sample(range(4095), w)
        errs = {p: rng.randrange(1, 4096) for p in pos}
        s = make_syndrome(errs)
        sigma, omega, info = zrs_eea_forward_and_check(s, max_gap_supported=3, delay=2)
        if info["status"] != "ok":
            gap_counts[4] += 1
            continue
        g = max(1, info["max_active_gap"])
        gap_counts[min(g, 4)] += 1
        if info["v0_zero_hits"] > 0:
            v0_zero_shots += 1
            v0_zero_total += info["v0_zero_hits"]
        # Verify full decode on first 200 shots + any shot with gap>=2 or v0_zero_hits>0
        if shot < 200 or g >= 2 or info["v0_zero_hits"] > 0:
            assert decode_and_verify(sigma, omega, errs), f"Decode mismatch shot={shot}"
    print(f"20,000 DQI shots complete! gap_counts={gap_counts}, v0_zero_shots={v0_zero_shots} (hits={v0_zero_total})")


if __name__ == "__main__":
    main()
