import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles()
pid = sys.argv[1]; U = [int(x) for x in sys.argv[2].split(',')]
s, t, L = P[pid]
print("S=", s)
for T in t:
    best = None
    for a in range(len(U)):
        for b in range(a, len(U)):
            H = U[a]*U[b]
            q = round(T / H)
            if q < 1: continue
            r = T - q*H
            sc = abs(r)
            if best is None or (q.bit_length() + abs(r).bit_length()) < best[0]:
                best = (q.bit_length() + abs(r).bit_length(), a, b, q, r)
    _, a, b, q, r = best
    # 2-stage: find factor f2 of q s.t. r mod f2 small
    alt = []
    for f2 in range(2, min(q, 5000)+1):
        if q % f2: continue
        m = round(r / f2); d2 = r - f2*m
        f1 = q // f2
        d0 = round(m / f1); d1 = m - f1*d0
        alt.append((abs(d0)+abs(d1)+abs(d2), f1, f2, d0, d1, d2))
    alt.sort()
    print(f"T={T} = {q}*U{a}U{b} + {r}   " + (f"| 2stage: {alt[0][2]}*({alt[0][1]}*(H+{alt[0][3]})+{alt[0][4]})+{alt[0][5]}" if alt else ""))
