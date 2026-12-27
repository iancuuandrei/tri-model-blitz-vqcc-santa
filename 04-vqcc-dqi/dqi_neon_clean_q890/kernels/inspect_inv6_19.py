# SPDX-License-Identifier: Apache-2.0
"""Understand the exact algebraic structure of 19-T GF(2^6) inversion so we can derive our own clean-from-source version."""
import sys
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-voodoo/qv")
import qhdl_kmb as K

k = K.read("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-voodoo/qv/templates/gf64_inverse19_records.kmb")
d = K.Decoder(k)

def deg_anf(v):
    f = v.copy()
    for bit in range(6):
        for m in range(64):
            if m & (1 << bit):
                f[m] ^= f[m ^ (1 << bit)]
    return max((bin(m).count("1") for m in range(64) if f[m]), default=0)

st = np.zeros((22, 64), dtype=np.uint8)
for b in range(6):
    st[b] = (np.arange(64) >> b) & 1

tofc = 0
for i in range(len(k.op_types)):
    txt = d.text(i).split()
    op = txt[0]
    if op == "X":
        st[int(txt[1][1:])] ^= 1
    elif op == "CX" and txt[1].startswith("q"):
        st[int(txt[2][1:])] ^= st[int(txt[1][1:])]
    elif op == "SWAP":
        a, b = int(txt[1][1:]), int(txt[2][1:])
        st[a], st[b] = st[b].copy(), st[a].copy()
    elif op in ("CCX", "INIT_AND") and txt[1].startswith("q") and txt[2].startswith("q"):
        a, b, c = int(txt[1][1:]), int(txt[2][1:]), int(txt[3][1:])
        tofc += 1
        da, db, dc = deg_anf(st[a]), deg_anf(st[b]), deg_anf(st[c])
        st[c] ^= (st[a] & st[b])
        dc2 = deg_anf(st[c])
        print(f"T{tofc:2d} op={i:4d} {op:8s} q{a:2d}(d{da}) & q{b:2d}(d{db}) -> q{c:2d}(d{dc}->d{dc2})")
    elif op in ("HMR", "R"):
        q = int(txt[1][1:])
        dq = deg_anf(st[q])
        print(f"    op={i:4d} {op:8s} q{q:2d}(d{dq})")
        st[q] = 0

F6 = km.GF2Field(6)
exp = np.array([F6.invert(x) if x else 0 for x in range(64)])
for q in range(22):
    if st[q].any():
        matches = [b for b in range(6) if np.array_equal(st[q], (exp >> b) & 1)]
        print(f"Final q{q:2d}: nonzero (deg {deg_anf(st[q])}), matches inv bit={matches}")
