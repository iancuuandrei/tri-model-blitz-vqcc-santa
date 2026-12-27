# SPDX-License-Identifier: Apache-2.0
"""Fast exact real-steering + real-W benchmark for the true zero/low-thrashing finalists
on Target A (11,127,37) and Target B (28,63,24,columns).
"""
from __future__ import annotations
import ctypes, math, time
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
    raise ValueError("Cannot release")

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


def bench_streaming(label, H, h_bits, s_hi, lo_rem, enc, cap_hi, W_pairs, J, Q, T_non, lam, n_threads=8):
    t0 = time.time()
    rng = np.random.default_rng(7777 + H * 13 + cap_hi + W_pairs)
    maskH = (1 << H) - 1
    base = {0: maskH}
    for j in range(h_bits):
        base[1 + j] = sum((((h >> j) & 1) << h) for h in range(H))
    S_b = _span(list(base.values()))
    for j in range(s_hi):
        while True:
            v = sum(int(rng.integers(0, 2)) << h for h in range(H))
            if _solve(S_b, v) is None:
                base[1 + h_bits + j] = v; _add(S_b, v, 0); break
    n_base = len(base)
    free_vals = list(base.values())

    pairs = [(sum(int(rng.integers(0, 2)) << h for h in range(H)) & ~1,
              sum(int(rng.integers(0, 2)) << h for h in range(H)) & ~1)
             for _ in range(W_pairs)]

    # Build anchors only until quad(base+anc) + (cap - len(q)) >= H + 12
    q = base.copy(); next_id = n_base
    S_q = {}
    for v in base.values(): _add(S_q, v, 0)
    b_nc = [v for k, v in base.items() if k != 0]
    for x, y in combinations(b_nc, 2): _add(S_q, x & y, 0)
    live_q = list(base.values()); anchors = []; n_anc = 0
    while len(S_q) < H and len(S_q) + (cap_hi - len(q)) < H + 10 and n_anc < 10:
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
        q[next_id] = best; next_id += 1; anchors.append(best)
        _add(S_q, best, 0)
        for u in pool: _add(S_q, best & u, 0)
        live_q.append(best); n_anc += 1

    # #59-style lock-order: put n_lock prefix pairs first so suffix has minimal rank!
    pairs_flat = [x for F, G in pairs for x in (F, G)]
    anc_pack = free_vals + anchors
    n_lock = max(1, W_pairs - (H - len(anc_pack) - 2) // 2)
    ord_arr = (ctypes.c_int * W_pairs)()
    suf_rk = lib.order_greedy_suf_192(
        W_pairs, len(anc_pack), _pack192(anc_pack), _pack192(pairs_flat),
        min(W_pairs, n_lock), 600, 999 + H + W_pairs, ord_arr
    )
    pairs = [pairs[int(ord_arr[i])] for i in range(W_pairs)]
    lock_t = [x for F, G in pairs[:n_lock] for x in (F, G)]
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

    n_hi = n_anc
    # Phase 1A: grow to cap_hi with lock awareness
    while len(q) < cap_hi:
        d_cur = len(q)
        S_cur = _span(list(q.values()))
        rem_l = [v for v in lock_t if _solve(S_cur, v) is None]
        if rem_l and (2 * d_cur + len(rem_l) >= H - 20):
            got = steer_one(rem_l, 4_000_000)
            if got is not None:
                q[next_id] = got[0]; next_id += 1; n_hi += 1; continue
        need = []
        St = S_cur.copy()
        for v in all_t:
            if _add(St, v, 0) is None: need.append(v)
            if len(St) == H: break
        if not need: break
        got = None
        for slack in (12, 8, 6, 4, 2, 0, -4):
            nw = min(len(need), max(1, H - 2 * d_cur + 2 - min(d_cur - 4, slack)))
            got = steer_one(need[:nw], 1 << max(7, min(18, slack + 8)))
            if got is not None: break
        if got is None: got = steer_one(need, 2_000_000)
        if got is None:
            print(f"{label:34s} | FAIL_P1 at d={d_cur}/{cap_hi} ({time.time()-t0:.1f}s)", flush=True); return
        q[next_id] = got[0]; next_id += 1; n_hi += 1

    # Phase 1B: lock remaining lock_t protecting anchors
    while True:
        S_cur = _span(list(q.values()))
        rem_l = [v for v in lock_t if _solve(S_cur, v) is None]
        if not rem_l: break
        phi = _choose_phi(list(q.values()), anchors + lock_t, free_vals, H)
        hits = [k for k, val in q.items() if (val & phi).bit_count() & 1]
        t = next(k for k in hits if k not in base)
        for k in hits:
            if k != t: q[k] ^= q[t]
        del q[t]
        got = steer_one(rem_l, 8_000_000)
        if got is None:
            print(f"{label:34s} | FAIL_P1B ({time.time()-t0:.1f}s)", flush=True); return
        q[next_id] = got[0]; next_id += 1; n_hi += 1

    # Phase 2: stream remaining pairs with Belady-style lookahead
    n_p2 = 0
    for pi, (F, G) in enumerate(pairs):
        fut = all_t[2 * pi :]
        for v in (F, G):
            if _solve(_span(list(q.values())), v) is not None: continue
            phi = _choose_phi(list(q.values()), [v] + fut[:160], free_vals, H)
            hits = [k for k, val in q.items() if (val & phi).bit_count() & 1]
            t = next(k for k in hits if k not in base)
            for k in hits:
                if k != t: q[k] ^= q[t]
            del q[t]
            got = steer_one([v], 16_000_000)
            if got is None:
                print(f"{label:34s} | FAIL_P2 at {pi}/{W_pairs} (2d-H={2*len(q)-H}, {time.time()-t0:.1f}s)", flush=True); return
            q[next_id] = got[0]; next_id += 1; n_hi += 1; n_p2 += 1

    okT = _terminal_ok(base, q, H)
    tot_k1 = n_hi + lo_rem + enc + W_pairs
    K = math.ceil(75 / J)
    n_last = 75 - (K - 1) * J
    # Estimate k=0 (no sign-gauge -> +J+4) and k=last
    c_0 = tot_k1 + J + 5
    if n_last == J:
        c_last = tot_k1
    else:
        W_last = int(round(W_pairs * (n_last / J)))
        hi_last = max(H - n_base, min(n_hi, int(round(H - n_base + max(0, 2 * W_last - H) * 0.5))))
        c_last = hi_last + lo_rem + enc + W_last
    pass_tot = c_0 + (K - 2) * tot_k1 + c_last
    score = lam * Q * (T_non + 2 * pass_tot) / 1e6
    print(f"{label:34s} | hi={n_hi:3d}(min={H-n_base:3d},p2={n_p2:3d},okT={int(okT)}) lo={lo_rem} enc={enc} W={W_pairs:3d} -> k1={tot_k1:3d} | pass~{pass_tot:4d} -> {score:6.2f}M ({time.time()-t0:4.1f}s)", flush=True)


def main():
    # (label, H, h_bits, s_hi, lo_rem, enc, cap_hi, W_pairs, J, Q, T_non, lam)
    tests = [
        # Target A J=5 M=8: 5 sign-gauge = 5 pure-high (lo=4) vs 4 low + 1 high (lo=0)
        ("A J=5 M=8 (5sg_hi, lo=4, W=95)",   184, 8, 5, 4, 0, 92,  95, 5, 405, 6439, 46.925204247),
        ("A J=5 M=8 (5sg_hi, lo=4, W=96)",   184, 8, 5, 4, 0, 92,  96, 5, 405, 6439, 46.925204247),
        ("A J=5 M=8 (4lo+1hi, lo=0, W=95)",  184, 8, 1, 0, 0, 92,  95, 5, 405, 6439, 46.925204247),
        # Target A J=6 M=8: 6 sign-gauge = 6 high (lo=4, cap=86) vs 4 low + 2 high (lo=0, cap=86)
        ("A J=6 M=8 (6sg_hi, lo=4, W=114)",  184, 8, 6, 4, 0, 86, 114, 6, 412, 6439, 46.925204247),
        ("A J=6 M=8 (6sg_hi, lo=4, W=115)",  184, 8, 6, 4, 0, 86, 115, 6, 412, 6439, 46.925204247),
        # Target A J=5 M=9: H=168 (enc=10, 5 sg_hi, lo=5, cap=91) or H=164 (enc=6)
        ("A J=5 M=9 H=164 (5hi, lo=4, W=110)", 164, 8, 5, 4, 6, 91, 110, 5, 405, 6439, 46.925204247),
        ("A J=6 M=9 H=164 (6hi, lo=4, W=132)", 164, 8, 6, 4, 6, 85, 132, 6, 412, 6439, 46.925204247),
        # Target B J=5 M=10: H=184 EXACT (5hi, lo=5, enc=6, cap=90, W=124)
        ("B J=5 M=10 H=184 (5hi, W=126)",    184, 8, 5, 5, 6, 90, 126, 5, 390, 5885, 46.929163043),
        ("B J=6 M=10 H=184 (6hi, W=150)",    184, 8, 6, 5, 6, 84, 150, 6, 397, 5885, 46.929163043),
    ]
    for args in tests:
        bench_streaming(*args)


if __name__ == "__main__":
    main()
