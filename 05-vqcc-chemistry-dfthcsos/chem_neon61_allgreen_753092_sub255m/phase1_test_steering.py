# SPDX-License-Identifier: Apache-2.0
"""Test ACTUAL 1-CCX streaming steering (hi CCX count + misses + terminal anchors + wall time)
for our top 6 contenders C1..C6 using involution59.dll's AVX-512 steer_192_mt!
"""
from __future__ import annotations
import ctypes, time
from itertools import combinations
from pathlib import Path
import numpy as np

DLL = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll")
lib = ctypes.CDLL(str(DLL))
lib.steer_192_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
lib.steer_192_mt.restype = ctypes.c_int
lib.order_greedy_suf_192.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int),
]
lib.order_greedy_suf_192.restype = ctypes.c_int


def _bits(x):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb

def _pack192(ints):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr

def _add(S, x, tag=0):
    t = tag
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]; x ^= vx; t ^= vt
        else:
            S[p] = (x, t); return None
    return t

def _span(vecs):
    S = {}
    for x in vecs: _add(S, x, 0)
    return S

def _solve(S, x):
    t = 0
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]; x ^= vx; t ^= vt
        else:
            return None
    return t

def _choose_phi(live_vals, fut, free_vals, H):
    S = _span(free_vals)
    T = _span(live_vals)
    for x in fut:
        if len(T) == len(S) + 1 and _solve(T, x) is not None:
            if _solve(S, x) is None: continue
        else:
            _add(S, x, 0); _add(T, x, 0)
        if len(S) == H - 1: break
    for x in live_vals:
        v = x
        while v and (v.bit_length() - 1) in S:
            v ^= S[v.bit_length() - 1][0]
        if v:
            mb = v.bit_length() - 1
            phi = 1 << mb
            for j in sorted(S):
                if j > mb and (S[j][0] & phi).bit_count() & 1:
                    phi ^= 1 << j
            return phi
    raise ValueError("Cannot release non-free live direction")

def _extend_quad(S, live, i, H):
    _add(S, live[i], 0)
    for j in live:
        if i == 0 or j == 0 or i == j: continue
        if len(S) == H: break
        _add(S, live[i] & live[j], 0)

def _terminal_ok(base, cache, H):
    live = base.copy()
    q = cache.copy()
    pending = [i for i in q if i not in base]
    S = {}
    for i in live: _extend_quad(S, live, i, H)
    while pending:
        R = S.copy()
        hit = None
        for i in pending:
            if _add(R, q[i], 0) is not None:
                hit = i; break
        if hit is None: return False
        live[hit] = q[hit]; pending.remove(hit)
        _extend_quad(S, live, hit, H)
    return True


def test_steering_config(label: str, H: int, h_bits: int, s_hi: int, cap_hi: int, W_pairs: int, n_threads: int = 8):
    t0 = time.time()
    rng = np.random.default_rng(12345 + H * 17 + cap_hi)
    maskH = (1 << H) - 1
    # Base permanent high vectors: 0=const1, 1..h_bits=addr, h_bits+1..h_bits+s_hi=random sign-gauge pure-high!
    base = {0: maskH}
    for j in range(h_bits):
        base[1 + j] = sum((((h >> j) & 1) << h) for h in range(H))
    S_b = _span(list(base.values()))
    for j in range(s_hi):
        while True:
            v = sum(int(rng.integers(0, 2)) << h for h in range(H))
            if _solve(S_b, v) is None:
                base[1 + h_bits + j] = v
                _add(S_b, v, 0)
                break
    n_base = len(base)
    free_vals = list(base.values())

    # Generate W_pairs random high-target pairs (F, G) in F_2^H (exact worst-case random distribution!)
    pairs = []
    for _ in range(W_pairs):
        F = sum(int(rng.integers(0, 2)) << h for h in range(H)) & ~1
        G = sum(int(rng.integers(0, 2)) << h for h in range(H)) & ~1
        pairs.append((F, G))

    # Build cascaded anchors until quad(base + anc) + (cap_hi - n_base - n_anc) >= H + 12
    q = base.copy()
    next_id = n_base
    S_q = {}
    for v in base.values(): _add(S_q, v, 0)
    b_nc = [v for k, v in base.items() if k != 0]
    for x, y in combinations(b_nc, 2): _add(S_q, x & y, 0)
    live_q = list(base.values())
    n_anc = 0
    anchors = []
    while len(S_q) < H and len(S_q) + (cap_hi - len(q)) < H + 10 and n_anc < 12:
        S_cur = _span(list(q.values()))
        pool = [v for v in live_q if v != maskH]
        best = None; best_g = -1
        for _ in range(60):
            mx = int(rng.integers(1, 1 << len(pool)))
            my = int(rng.integers(1, 1 << len(pool)))
            if mx == my: continue
            vx = 0
            for b in _bits(mx): vx ^= pool[b]
            vy = 0
            for b in _bits(my): vy ^= pool[b]
            p = vx & vy
            if _solve(S_cur, p) is not None: continue
            St = S_q.copy()
            g = int(_add(St, p, 0) is None)
            for u in pool:
                if _add(St, p & u, 0) is None: g += 1
            if g > best_g: best_g = g; best = p
        if best is None: break
        q[next_id] = best; next_id += 1
        anchors.append(best)
        _add(S_q, best, 0)
        for u in pool: _add(S_q, best & u, 0)
        live_q.append(best)
        n_anc += 1

    # Order pairs via greedy-suffix
    pairs_flat = [x for F, G in pairs for x in (F, G)]
    anc_pack = free_vals + anchors
    n_pref = max(1, W_pairs - (H - len(anc_pack)) // 2)
    ord_arr = (ctypes.c_int * W_pairs)()
    suf_rk = lib.order_greedy_suf_192(
        W_pairs, len(anc_pack), _pack192(anc_pack), _pack192(pairs_flat),
        min(W_pairs, n_pref), 400, 777 + H, ord_arr
    )
    pairs = [pairs[int(ord_arr[i])] for i in range(W_pairs)]
    all_t = [x for F, G in pairs for x in (F, G)]

    def steer_one(goals, budget):
        W_list = list(q.values())
        S_cur = _span(W_list)
        Z = [g for g in goals if _solve(S_cur, g) is None]
        if not Z: return None
        out = (ctypes.c_uint64 * 4)()
        sd = int(rng.integers(1, (1 << 62) - 1))
        st = lib.steer_192_mt(H, len(W_list), len(Z), _pack192(W_list), _pack192(Z), sd, budget, n_threads, out)
        if st < 0: return None
        ia = int(out[0]) | (int(out[1]) << 63)
        ib = int(out[2]) | (int(out[3]) << 64)
        xa = 0
        for b in _bits(ia): xa ^= W_list[b]
        xb = 0
        for b in _bits(ib): xb ^= W_list[b]
        return xa & xb, st

    # Grow to cap_hi using prefix targets
    n_hi = n_anc
    while len(q) < cap_hi:
        S_cur = _span(list(q.values()))
        need = []
        St = S_cur.copy()
        for v in all_t:
            if _add(St, v, 0) is None: need.append(v)
            if len(St) == H: break
        if not need: break
        got = None
        for slack in (10, 6, 4, 2, 0, -4):
            nw = min(len(need), max(1, H - 2 * len(q) + 2 - min(len(q) - 4, slack)))
            bud = 1 << max(7, min(18, slack + 8))
            got = steer_one(need[:nw], bud)
            if got is not None: break
        if got is None:
            got = steer_one(need, 2_000_000)
        if got is None:
            print(f"{label:32s} | FAIL_PREFIX at d={len(q)}/{cap_hi} ({time.time()-t0:.1f}s)", flush=True)
            return
        q[next_id] = got[0]; next_id += 1; n_hi += 1

    # Stream through all W_pairs!
    n_misses = 0
    max_steps = 0
    for pi, (F, G) in enumerate(pairs):
        fut = all_t[2 * pi :]
        for v in (F, G):
            if _solve(_span(list(q.values())), v) is not None:
                continue
            # Release 1 non-free live direction
            phi = _choose_phi(list(q.values()), [v] + fut[:120], free_vals, H)
            hits = [k for k, val in q.items() if (val & phi).bit_count() & 1]
            t = next(k for k in hits if k not in base)
            for k in hits:
                if k != t: q[k] ^= q[t]
            del q[t]
            # Steer v in 1 CCX!
            # Note: len(q) is now cap_hi - 1!
            ex = H - 2 * len(q) - 1
            bud = max(200_000, min(64_000_000, 16 << max(0, ex + 2)))
            got = steer_one([v], bud)
            if got is None:
                print(f"{label:32s} | FAIL_STREAM at pair {pi}/{W_pairs} (d={len(q)}, 2d-H={2*len(q)-H}, {time.time()-t0:.1f}s)", flush=True)
                return
            q[next_id] = got[0]; next_id += 1; n_hi += 1; n_misses += 1
            if got[1] > max_steps: max_steps = got[1]

    # Check terminal
    n_term = 0
    while not _terminal_ok(base, q, H) and n_term < 12:
        phi = _choose_phi(list(q.values()), [], free_vals, H)
        hits = [k for k, val in q.items() if (val & phi).bit_count() & 1]
        t = next(k for k in hits if k not in base)
        for k in hits:
            if k != t: q[k] ^= q[t]
        del q[t]
        # add random quad of base
        vals = [v for k, v in base.items() if k != 0]
        S_cur = _span(list(q.values()))
        for _ in range(200):
            mx = int(rng.integers(1, 1 << len(vals)))
            my = int(rng.integers(1, 1 << len(vals)))
            vx = 0
            for b in _bits(mx): vx ^= vals[b]
            vy = 0
            for b in _bits(my): vy ^= vals[b]
            p = vx & vy
            if _solve(S_cur, p) is None:
                q[next_id] = p; next_id += 1; n_hi += 1; n_term += 1; break
    ok_term = _terminal_ok(base, q, H)
    hi_min = H - n_base
    overhead = n_hi - hi_min
    print(f"{label:32s} | PASS! hi={n_hi:3d} (min={hi_min:3d}, ovh=+{overhead:2d}, anc={n_anc}, term={n_term}, okT={ok_term}) | max_st={max_steps:8d} | {time.time()-t0:5.1f}s", flush=True)


def main():
    tests = [
        # (label, H, h_bits, s_hi, cap_hi, W_pairs)
        ("C6b TargetA J=9  M=12 (2c-H=+0)",  128, 7, 2, 64, 271),
        ("C6  TargetA J=10 M=12 (2c-H=-12)", 128, 7, 3, 58, 300),
        ("C5  TargetA J=8  M=10 (2c-H=-8)",  152, 8, 2, 72, 200),
        ("C3  TargetA J=7  M=9  (2c-H=-10)", 168, 8, 2, 79, 156),
        ("C4a TargetA J=9  M=10 (2c-H=-16)", 148, 8, 3, 66, 223),
        ("C4b TargetA J=9  M=10 (2c-H=-20)", 152, 8, 3, 66, 223),
        ("C2a TargetA J=8  M=9  (2c-H=-18)", 164, 8, 3, 73, 176),
        ("C2b TargetA J=8  M=9  (2c-H=-22)", 168, 8, 3, 73, 176),
        ("C1  TargetA J=7  M=8  (2c-H=-24)", 184, 8, 3, 80, 136),
        ("C7  TargetB J=10 M=16 (2c-H=-7)",  115, 7, 0, 54, 392),
    ]
    for args in tests:
        test_steering_config(*args)


if __name__ == "__main__":
    main()
