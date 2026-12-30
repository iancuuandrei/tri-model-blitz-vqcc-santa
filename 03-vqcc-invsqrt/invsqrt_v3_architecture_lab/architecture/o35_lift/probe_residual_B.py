# SPDX-License-Identifier: Apache-2.0
"""Check residual q_hi - B(a5, a4, a3, a2) and C_hi - B(a5, a4, a3, a2)!!"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    A6 = M >> 7
    a = [(A6 >> i) & 1 for i in range(6)]
    q_hi = q >> 2
    C_hi = ((T & 3) + q) >> 2

    # B = A6[2..5] - 2*(a4^a5) - (a3^a5)
    B = (A6 >> 2) - 2 * (a[4] ^ a[5]) - (a[3] ^ a[5])
    B_chk = 5*a[5] + 2*a[4] + a[3] + a[2] + 4*(a[5]&a[4]) + 2*(a[5]&a[3])
    assert np.array_equal(B, B_chk)

    dq = q_hi - B
    dc = C_hi - B
    print("q_hi - B range:", [int(dq.min()), int(dq.max())], "hist:", dict(zip(*np.unique(dq, return_counts=True))))
    print("C_hi - B range:", [int(dc.min()), int(dc.max())], "hist:", dict(zip(*np.unique(dc, return_counts=True))))

    # Also test adding ONE MORE term: -(a3&a4) or (a4&a2) or -(a2^a5) or A4^2 >> 2!
    # Wait: what is (A6 >> 2)^2 >> 2?!
    A4 = A6 >> 2  # 4 bits: a2, a3, a4, a5!
    # Exact A4^2 / 4:
    # For A4 in 0..15:
    #   A4^2 / 4 = 4*a5 + 1*a4 + 0.25*a3 + 4*(a5&a4) + 2*(a5&a3) + 1*(a5&a2) + 1*(a4&a3) + 0.5*(a4&a2) + 0.25*(a3&a2)!
    B2 = 4*a[5] + a[4] + 4*(a[5]&a[4]) + 2*(a[5]&a[3]) + (a[5]&a[2]) + (a[4]&a[3])
    dq2 = q_hi - B2
    dc2 = C_hi - B2
    print("q_hi - (A4^2>>2 approx, 4 ANDs) range:", [int(dq2.min()), int(dq2.max())], "hist:", dict(zip(*np.unique(dq2, return_counts=True))))
    print("C_hi - (A4^2>>2 approx, 4 ANDs) range:", [int(dc2.min()), int(dc2.max())], "hist:", dict(zip(*np.unique(dc2, return_counts=True))))

    # Test EXACT A4^2 >> 2 (floor((A6>>2)^2 / 4)):
    B_ex4 = (A4 * A4) >> 2
    print("q_hi - (A4^2>>2) range:", [int((q_hi - B_ex4).min()), int((q_hi - B_ex4).max())], "hist:", dict(zip(*np.unique(q_hi - B_ex4, return_counts=True))))
    print("C_hi - (A4^2>>2) range:", [int((C_hi - B_ex4).min()), int((C_hi - B_ex4).max())], "hist:", dict(zip(*np.unique(C_hi - B_ex4, return_counts=True))))

    # Test (A4 * (A4 + 1)) >> 2 (centered on A4 + 0.5!!):
    # Note: A6 = 4*A4 + r, r in 0..3, mean r = 1.5! So A6/4 = A4 + 0.375!
    # (A4 + 0.375)^2 / 4 ≈ (A4^2 + A4) / 4? No, (A6/4)^2 / 4 = A6^2 / 64 / 4 = q / 4!
    # Let's check (A4^2 + c*A4 + d) >> 2!
    for c in (0, 1, 2):
        for d in range(-2, 4):
            Be = (A4 * A4 + c * A4 + d) >> 2
            r_q = q_hi - Be
            r_c = C_hi - Be
            if (r_q.max() - r_q.min()) <= 2 or (r_c.max() - r_c.min()) <= 2:
                print(f"  (A4^2 + {c}*A4 + {d})>>2: q_hi-Be in [{r_q.min()},{r_q.max()}] (w={r_q.max()-r_q.min()}), C_hi-Be in [{r_c.min()},{r_c.max()}] (w={r_c.max()-r_c.min()})")

    # WAIT A SECOND!! CHECK A5 = A6 >> 1 (5 BITS: a1..a5)!!
    A5 = A6 >> 1
    for c in (-1, 0, 1, 2):
        for d in range(-4, 8):
            Be = (A5 * A5 + c * A5 + d) >> 4
            r_q = q_hi - Be
            r_c = C_hi - Be
            if (r_q.max() - r_q.min()) <= 1:
                print(f"  A5: (A5^2 + {c}*A5 + {d})>>4: q_hi-Be in [{r_q.min()},{r_q.max()}]! C_hi-Be in [{r_c.min()},{r_c.max()}]")
                break

if __name__ == "__main__":
    main()
