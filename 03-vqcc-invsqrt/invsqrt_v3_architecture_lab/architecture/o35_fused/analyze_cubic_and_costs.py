# SPDX-License-Identifier: Apache-2.0
"""Analyze exact NW.plan costs AND exact algebraic / bitwise AND counts for our finalist cubics!"""
import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(HERE))

import core
from core import NW

print("=== EXACT NW.plan(L_carries, C_clean) EXPECTED REVERSE COSTS ===")
print("  (Note: an n-bit row has L_carries = n-2 when m=0, n-1 when m=1 -> top_phase)")
for L in range(3, 9):
    row = f"  L={L:2d}:"
    for C in range(1, 7):
        res = NW.plan(L, C)
        if res is None or res[1] is None:
            row += f"  C={C}:  NONE  "
        else:
            row += f"  C={C}: {res[1]:6.2f}"
    print(row)

# Also check exact early-row (L+1)-bit and late-row (L+2)-bit rev costs for L=6 and L=7 vs free wires C_entry!
print("\n=== EXACT SINGLE-ROW REV COST vs C_entry (number of free wires BEFORE row starts) ===")
for L_bits in (6, 7):
    print(f"--- L_bits = {L_bits} ---")
    for kind, nbits in [("early (L+1)", L_bits + 1), ("late  (L+2)", L_bits + 2)]:
        line = f"  {kind} (n={nbits}, fwd={nbits-1:.0f}):"
        for C_entry in range(1, 6):
            if "early" in kind:
                # mhi=1,mlo_b=1 (1/4): nbits with top_phase -> L = nbits-2, C = C_entry+1
                # mhi=1,mlo_b=0 (1/4): nbits-1 with last_debt -> L = nbits-3, C = C_entry+1
                # mhi=0,mlo_a=1 (1/4): same as above
                # mhi=0,mlo_a=0 (1/4): same as above
                c_hi = NW.plan(nbits - 2, C_entry + 1)
                c_lo = NW.plan(nbits - 3, C_entry + 1)
                if c_hi and c_hi[1] is not None and c_lo and c_lo[1] is not None:
                    rev = 0.5 * c_hi[1] + 0.5 * c_lo[1]
                    line += f"  C={C_entry}:{rev:5.2f}"
                else:
                    line += f"  C={C_entry}: NONE"
            else:
                # mhi=1 (1/2): nbits with top_phase -> L = nbits-2, C = C_entry+1
                # mhi=0 (1/2): nbits-1 with top_phase -> L = nbits-3, C = C_entry+2 (c0 also freed!)
                c_hi = NW.plan(nbits - 2, C_entry + 1)
                c_lo = NW.plan(nbits - 3, C_entry + 2)
                if c_hi and c_hi[1] is not None and c_lo and c_lo[1] is not None:
                    rev = 0.5 * c_hi[1] + 0.5 * c_lo[1]
                    line += f"  C={C_entry}:{rev:5.2f}"
                else:
                    line += f"  C={C_entry}: NONE"
        print(line)

# Now verify exact algebraic bitwise identities for zc4q_even, 4qP_2and_milp30, zc4q_best, 4q_2and_m6nc, 4q_1and_m6nc!
print("\n=== EXACT BITWISE / ALGEBRAIC DECOMPOSITION CHECK ON ALL 128 INPUTS (m1..m7) ===")
idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1
m2 = (idx >> 5) & 1
m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1
m5 = (idx >> 2) & 1
m6 = (idx >> 1) & 1
m7 = idx & 1
q = 2 * m1 + m2
p34 = m3 & m4; p35 = m3 & m5
W = 16*m3 + 8*m4 + 4*m5 + 2*m6 + m7
W4 = 8*m3 + 4*m4 + 2*m5 + m6

cubics = {
    "zc4q_even": np.where(q == 0, 0, np.where(q == 1, 4*m3 + 2*m4,
                 np.where(q == 2, 8 + 8*m3 + 4*m4 + 2*m5 + 2*p34,
                                  28 + 16*m3 + 8*m4 + 4*m5 + 2*m6 + 2*p34))),
    "4qP_2and_milp30": 2 * np.where(q == 0, 0, np.where(q == 1, 2*m3 + m4 + m5,
                 np.where(q == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                                  14 + 8*m3 + 3*m4 + 2*m5 + m6 + 2*p34))),
    "zc4q_best": np.where(q == 0, 0, np.where(q == 1, 4*m3 + 2*m4 + (m5 | (1 - m3)),
                 np.where(q == 2, 8 + (W >> 1) + 2*p34 + p35,
                                  27 + W + m3 + 2*(p34 & (1 - m5)) + (p34 & m5)))),
    "4q_2and_m6nc": np.where(q == 0, 0, np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
                 np.where(q == 2, 8 + W4 + 2*p34 + p35,
                                  27 + 2*W4 + 2*p34 + p35))),
    "4q_1and_m6nc": np.where(q == 0, 0, np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
                 np.where(q == 2, 7 + W4 + m3 + m5 + p34,
                                  27 + 2*W4 + m5 + 2*p34))),
}

# Print ANF (algebraic normal form / degree) of each output bit b5..b0 for each cubic!
def anf_summary(f_bits, nvars=7):
    # Mobius transform over GF(2)^nvars
    a = f_bits.copy() & 1
    for i in range(nvars):
        step = 1 << i
        for j in range(0, 1 << nvars, 2 * step):
            a[j + step:j + 2 * step] ^= a[j:j + step]
    nz = np.flatnonzero(a)
    max_deg = max((int(x).bit_count() for x in nz), default=0)
    # Count monomials and factor out m1, m2
    return len(nz), max_deg

for name, mag in cubics.items():
    print(f"\n  [{name}] max={mag.max()} (even={bool(np.all((mag & 1) == 0))}):")
    for bit in range(5, -1, -1):
        fb = (mag >> bit) & 1
        nt, md = anf_summary(fb)
        # Also check how many vars it actually depends on:
        deps = [k + 1 for k in range(7) if np.any(fb != fb[idx ^ (1 << (6 - k))])]
        print(f"    b{bit} (wt {1<<bit:2d} in U = {1<<bit if bit==0 else 1<<(bit-1):2d}{'/2' if bit==0 else '  '} in P): "
              f"ANF_terms={nt:2d}, deg={md}, deps=m{deps}")
