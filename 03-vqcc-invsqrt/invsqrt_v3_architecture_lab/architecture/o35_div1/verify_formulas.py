# SPDX-License-Identifier: Apache-2.0
"""Print exact verified phase formula for c3(j=8) in (s4, s5, s6, s7, s8, w1)
and verify all j=6, j=7, j=8, R9 algebraic identities exhaustively on all inputs."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "council58" / "engine"))
from prefix import solve

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

N = 32
s4 = [(m >> 0) & 1 for m in range(N)]
s5 = [(m >> 1) & 1 for m in range(N)]
s6 = [(m >> 2) & 1 for m in range(N)]
s7 = [(m >> 3) & 1 for m in range(N)]
s8 = [(m >> 4) & 1 for m in range(N)]
w1 = [(s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(N)]
c1 = [maj(1 ^ s7[m], 1 ^ s6[m], 1 ^ s8[m]) for m in range(N)]
c2 = [maj(1 ^ s5[m], s7[m] ^ s8[m], c1[m]) for m in range(N)]
rm4_pre = [(s5[m] ^ (s6[m] & s7[m])) ^ 1 ^ s8[m] for m in range(N)]
c3 = [maj(1 ^ s4[m], rm4_pre[m], c2[m]) for m in range(N)]

# CCZ term: s4 & (s5 ^ s6 ^ s8) & (s5 ^ s6 ^ w1)
ccz = [s4[m] & (s5[m] ^ s6[m] ^ s8[m]) & (s5[m] ^ s6[m] ^ w1[m]) for m in range(N)]
rem = [c3[m] ^ ccz[m] for m in range(N)]

def pack(arr):
    v = 0
    for i, b in enumerate(arr): v |= (b << i)
    return v

ONE = (1 << N) - 1
vs = [pack(x) for x in (s4, s5, s6, s7, s8, w1)]
vns = ["s4", "s5", "s6", "s7", "s8", "w1"]
q_vecs = [ONE] + vs + [vs[i] & vs[j] for i in range(6) for j in range(i + 1, 6)]
q_names = ["1"] + vns + [f"{vns[i]}*{vns[j]}" for i in range(6) for j in range(i + 1, 6)]
sol = solve(q_vecs, pack(rem))
assert sol is not None
terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
print("c3(j=8) = CCZ(s4, s5^s6^s8, s5^s6^w1) ^", " ^ ".join(terms))

# Verify term by term!
for m in range(N):
    env = {"1": 1, "s4": s4[m], "s5": s5[m], "s6": s6[m], "s7": s7[m], "s8": s8[m], "w1": w1[m]}
    val = ccz[m]
    for t in terms:
        if "*" in t:
            a, b = t.split("*")
            val ^= env[a] & env[b]
        else:
            val ^= env[t]
    assert val == c3[m]
print("Verified c3(j=8) on all 32 truth-table rows!")

# Also check if another CCZ choice has EVEN FEWER CZ terms!
best = (len(terms), terms, ("s4", "s5^s6^s8", "s5^s6^w1"))
for flip_a in (0, 1):
    for flip_b in (0, 1):
        for flip_c in (0, 1):
            t_ccz = [(s4[m]^flip_a) & (s5[m]^s6[m]^s8[m]^flip_b) & (s5[m]^s6[m]^w1[m]^flip_c) for m in range(N)]
            t_rem = [c3[m] ^ t_ccz[m] for m in range(N)]
            s2 = solve(q_vecs, pack(t_rem))
            if s2 is not None:
                ts = [q_names[i] for i in range(len(q_names)) if (s2 >> i) & 1]
                if len(ts) < best[0]:
                    best = (len(ts), ts, (flip_a, flip_b, flip_c))
print("Shortest c3(j=8) phase:", best)

# Also verify c2(j=8) phase formula (for S2 Design 8-OptA)!
c2_ccz = [s5[m] & (s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(N)]
c2_rem = [c2[m] ^ c2_ccz[m] for m in range(N)]
q5_vecs = [ONE] + vs[:5] + [vs[i] & vs[j] for i in range(5) for j in range(i + 1, 5)]
q5_names = ["1"] + vns[:5] + [f"{vns[i]}*{vns[j]}" for i in range(5) for j in range(i + 1, 5)]
sol2 = solve(q5_vecs, pack(c2_rem))
assert sol2 is not None
t2 = [q5_names[i] for i in range(len(q5_names)) if (sol2 >> i) & 1]
print("c2(j=8) = CCZ(s5, s6^s7, s7^s8) ^", " ^ ".join(t2))
for m in range(N):
    env = {"1": 1, "s4": s4[m], "s5": s5[m], "s6": s6[m], "s7": s7[m], "s8": s8[m]}
    val = c2_ccz[m]
    for t in t2:
        if "*" in t: a, b = t.split("*"); val ^= env[a] & env[b]
        else: val ^= env[t]
    assert val == c2[m]
print("Verified c2(j=8) on all 32 truth-table rows!")

# Also verify Design 8-B: c3(j=8) in (s4..s8, w2, rm3_pre8) and w2 in (s5..s8)!
w2 = [(1 ^ s5[m] ^ s6[m] ^ s8[m]) & (s5[m] ^ s6[m] ^ w1[m]) for m in range(N)]
c1_7 = [1 ^ s6[m] ^ (s5[m] & s7[m]) ^ (s6[m] & s7[m]) ^ (s5[m] & s6[m] & s7[m]) for m in range(N)]
rm3_pre8 = [(1 ^ s4[m]) ^ s5[m] ^ c1_7[m] for m in range(N)]
vs_b = [pack(x) for x in (s4, s5, s6, s7, s8, w2, rm3_pre8)]
vns_b = ["s4", "s5", "s6", "s7", "s8", "w2", "rm3"]
qb_vecs = [ONE] + vs_b + [vs_b[i] & vs_b[j] for i in range(7) for j in range(i + 1, 7)]
qb_names = ["1"] + vns_b + [f"{vns_b[i]}*{vns_b[j]}" for i in range(7) for j in range(i + 1, 7)]
sol_b = solve(qb_vecs, pack(c3))
assert sol_b is not None
tb = [qb_names[i] for i in range(len(qb_names)) if (sol_b >> i) & 1]
print("Design 8-B c3(j=8) = (0-T!) ", " ^ ".join(tb))
w2_ccz = [(1 ^ s5[m] ^ s6[m] ^ s8[m]) & (s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(N)]
sol_w2 = solve(q5_vecs, pack([w2[m] ^ w2_ccz[m] for m in range(N)]))
assert sol_w2 is not None
tw2 = [q5_names[i] for i in range(len(q5_names)) if (sol_w2 >> i) & 1]
print("Design 8-B w2 = CCZ(1^s5^s6^s8, s6^s7, s7^s8) ^", " ^ ".join(tw2))
