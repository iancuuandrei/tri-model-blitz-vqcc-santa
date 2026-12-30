"""Analyze fusion36 reverse NORM: routes, U products, postponed switches, and 2.75 T HMR repairs."""
import sys
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np

# Inspect reverse NORM routes from norm_root.py
routes = (
    (
        [0, 7, [0], []],
        [2, 5, [0], []],
        [4, 3, [0], []],
        [6, 1, [0], ['a8']],
        [8, 9, [0, 5], ['a2', 'a6']],
        [0, 4, [2], ['a7']],
        [0, 8, [0, 1, 2, 3, 4, 5], []],
        [0, 10, [0, 1, 4, 5], ['a6']],
        [2, 6, [0, 1, 2], []],
        [2, 8, [1], []],
        [2, 10, [2, 3, 4, 6], ['a8']],
        [4, 6, [1], []],
        [1, 3, [0, 1], ['hm']],
        [5, 7, [0, 1], []],
        [1, 5, [0, 1, 2], []],
        [1, 9, [1, 2, 3, 6], []],
        [3, 7, [0, 2], []],
    ),
    (
        [7, 3, [2, 4], ['b8']],
        [9, 1, [1, 2, 3, 6], []],
        [9, 5, [0, 1, 2, 4], []],
        [5, 3, [0, 1], ['b7', 'b8', 'hm']],
        [9, 7, [1], []],
        [4, 0, [1, 2], []],
        [6, 2, [2], ['hm']],
        [4, 2, [1], ['b6']],
        [8, 0, [1, 2, 3, 6], []],
        [8, 6, [0, 1], []],
        [10, 0, [0, 1, 5, 6], ['b2', 'b8']],
        [10, 2, [0, 2, 3], ['b8', 'hm']],
        [2, 1, [0, 5], []],
        [4, 5, [0, 6], ['hm']],
        [6, 9, [0], []],
        [8, 7, [0], []],
        [10, 3, [0], ['b7', 'b8', 'hm']],
    ),
)

# Check what U[0..6] are for k in 0..9!
# U = [f0, f1, f2, f3, f0&f1, f0&f2, f1&f2]
def u_vec(k):
    f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
    return [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]

for lane, rt in enumerate(routes):
    print(f"=== Reverse NORM Lane {lane}: {len(rt)} switches ===")
    # Check truth table of each switch over k=0..9 and trace permutation!
    for idx, (a, b, idxs, recs) in enumerate(rt):
        mask = 0
        for k in range(10):
            uv = u_vec(k)
            c = 0
            for j in idxs:
                c ^= uv[j]
            if c:
                mask |= (1 << k)
        # Express mask in terms of P1..P9! (P_t = [k >= t])
        terms = [t for t in range(10) if ((mask >> t) & 1) ^ (((mask >> (t-1)) & 1) if t else 0)]
        print(f"  sw {idx:2d}: ({a:2d},{b:2d}) U={idxs} recs={recs} k_mask={mask:010b} P_terms={terms}")

    # Verify reverse shift (applied from idx=16 down to 0) on input [None*k, 0..10-k] -> [0..10-k, None*k]
    for k in range(10):
        st = [None] * k + list(range(11 - k))
        uv = u_vec(k)
        for a, b, idxs, _ in reversed(rt):
            c = 0
            for j in idxs:
                c ^= uv[j]
            if c:
                st[a], st[b] = st[b], st[a]
        assert st == list(range(11 - k)) + [None] * k, (lane, k, st)
    print(f"  Lane {lane} verified for all k=0..9!")

# NOW CHECK: In forward NET11 (17 switches) and NET10 (15 switches), what is the dimension of the
# control truth tables over GF(2) on k in 0..9?!
from norm_root import NET11, NET10
for name, net in [("NET11", NET11), ("NET10", NET10)]:
    masks = []
    for _, a, b, terms in net:
        m = 0
        for k in range(10):
            if sum(1 for t in terms if k >= t) & 1:
                m |= (1 << k)
        masks.append(m)
    # Check which masks lie in span(U) (the 7-dim space [f0, f1, f2, f3, f0f1, f0f2, f1f2])!
    u_masks = [sum(u_vec(k)[j] << k for k in range(10)) for j in range(7)]
    basis = {}
    for w in u_masks:
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w; break
            w ^= basis[p]
    in_u = 0
    out_u = []
    for idx, m in enumerate(masks):
        z = m
        while z:
            p = z.bit_length() - 1
            if p not in basis:
                break
            z ^= basis[p]
        if z == 0:
            in_u += 1
        else:
            out_u.append((idx, net[idx][1:3], bin(m)))
    print(f"\n{name}: {in_u}/{len(masks)} switches lie in 7-dim span(U); outside: {len(out_u)}")
    for item in out_u:
        print("  outside:", item)
