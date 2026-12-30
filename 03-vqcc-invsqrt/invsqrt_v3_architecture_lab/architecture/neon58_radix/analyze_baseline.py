#!/usr/bin/env python3
"""Baseline audit of fusion36 division rows + quantitative design space sweep
for radix-4 SRT, Svoboda-Tung prescaling, and collapsed 2-digit non-restoring."""

import json
import math
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

import invsqrt_fc_narrow as NW


def audit_fusion36():
    build = json.loads((FUSION / "output" / "build.json").read_text())
    stages = json.loads((REPO / "architecture" / "chair" / "fusion_replay" / "output" / "stages.json").read_text())
    print("=== FUSION36 Q36 CONTROL ===")
    print(f"Expected Toffolis: {stages['expected_toffolis']:.4f}")
    print(f"Rotation equiv:    {stages['rotation_equivalents']:.6f} (+ direct T = {stages['direct_t']*0.25:.2f})")
    print(f"Analytical score:  {stages['expected_score']:.5f}")
    gap = (stages["expected_score"] - 58000.0) / 36.0
    print(f"Toffoli savings needed for < 58,000 at Q36: > {gap:.4f} T")
    print()
    div_total = 0.0
    for st in stages["stages"]:
        if st["stage"] in ("DIV1", "DIV2", "BM_HEAD", "BM", "BM_TAIL"):
            div_total += st["expected"]
        print(f"  {st['stage']:10s} peak={st['peak']:2d}  fwd={st['forward']:6.2f}  rev={st['reverse']:6.2f}  tot={st['expected']:6.2f}")
    print(f"Total across DIV1+DIV2+BM_HEAD+BM+BM_TAIL = {div_total:.2f} T ({100*div_total/stages['expected_toffolis']:.1f}% of all Toffolis)")

    by_st = defaultdict(list)
    for r in build["rows"]:
        by_st[r[0]].append(r)
    print("\n=== LOGGED ADDER ROWS (w, C_fwd, C_rev, fwd, rev, total) ===")
    for st in ("DIV1", "DIV2", "BM", "BM_TAIL"):
        rs = by_st[st]
        tot_f = sum(r[6] for r in rs)
        tot_r = sum(r[7] for r in rs)
        print(f"\n[{st}] count={len(rs)} logged_fwd={tot_f:.2f} logged_rev={tot_r:.2f} logged_tot={tot_f+tot_r:.2f}")
        for idx, r in enumerate(rs):
            w = len(r[1])
            src = r[2]
            cin = r[3]
            L = max(0, w - 2 - NW.free_prefix(src, w, cin))
            print(f"  row {idx:2d}: w={w:2d} L={L:2d} C_fwd={r[4]:2d} C_rev={r[5]:2d} fwd={r[6]:5.2f} rev={r[7]:5.2f} sum={r[6]+r[7]:5.2f} src0={src[0]} cin={cin}")


def sweep_srt_pd_table():
    """Find minimal-bit SRT radix-4 (q in {-2,-1,0,1,2}) PD-plot selection rules for d = 257+2v."""
    print("\n=== RADIX-4 SRT (q in {-2,-1,0,1,2}) PD-TABLE ANALYSIS ===")
    ds = [257 + 2 * v for v in range(128)]
    # Invariant: |R_after| <= floor(2*d/3) -> before step: |R| <= 4*floor(2*d/3) + 3
    # Actually check exact discrete fixed point:
    # We want R_after in [-B(d), B(d)] where 4*B(d) + 3 - 2*d <= B(d) => 3*B(d) <= 2*d - 3 => B(d) = (2*d - 3)//3
    # Wait: if R in [-2d/3, 2d/3] exact, bringing down 2 unsigned bits b in {0,1,2,3}:
    # 4*R + b in [4*R_min, 4*R_max + 3]. If we want R_new in [R_min, R_max]:
    # 4*R_min >= -2*d + R_min => R_min >= -2*d/3
    # 4*R_max + 3 <= 2*d + R_max => R_max <= (2*d - 3)/3
    # Check integer bounds:
    # Wait: for signed symmetric division (like non-restoring), bits brought down are 0..3 (or sign-extended).
    # Let's check R_min = -(2*d)//3, R_max = (2*d - 3)//3:
    for shift in (6, 7):
        step = 1 << shift
        print(f"\nChecking thresholds restricted to multiples of {step} (2^{shift}):")
        # T1(v_hi) must satisfy: for all d in bucket,
        #   if R >= T1 -> q=+1 ok => T1 >= R_min + d = d - (2*d)//3
        #   if R < T1  -> q=0  ok => T1 - 1 <= R_max => T1 <= (2*d - 3)//3 + 1
        #   if R < -T1 -> q=-1 ok => -T1 - 1 <= R_max - d => T1 >= d - (2*d-3)//3 - 1
        #   if R >= -T1 -> q=0 ok => -T1 >= R_min => T1 <= (2*d)//3
        # Similarly T2(v_hi):
        #   q=+2 ok at R>=T2: T2 >= 2*d + R_min
        #   q=+1 ok at R<T2:  T2 - 1 <= d + R_max
        #   q=-2 ok at R<-T2: -T2 - 1 <= -d + R_max => T2 >= d - R_max - 1? No: R+2d <= R_max => R <= R_max - 2d, so -T2 - 1 <= R_max - 2d => T2 >= 2d - R_max - 1
        #   q=-1 ok at R>=-T2: -T2 + d >= R_min => T2 <= d - R_min
        for kbits in (0, 1, 2, 3, 4):
            nb = 1 << kbits
            ok1 = True
            ok2 = True
            t1s = []
            t2s = []
            for b in range(nb):
                v_lo = b << (7 - kbits)
                v_hi = ((b + 1) << (7 - kbits)) - 1
                sub_d = [257 + 2 * v for v in range(v_lo, v_hi + 1)]
                lo1 = max(max(d - (2 * d) // 3, d - (2 * d - 3) // 3 - 1) for d in sub_d)
                hi1 = min(min((2 * d - 3) // 3 + 1, (2 * d) // 3) for d in sub_d)
                lo2 = max(max(2 * d - (2 * d) // 3, 2 * d - (2 * d - 3) // 3 - 1) for d in sub_d)
                hi2 = min(min(d + (2 * d - 3) // 3 + 1, d + (2 * d) // 3) for d in sub_d)
                c1 = [t for t in range(0, 1024, step) if lo1 <= t <= hi1]
                c2 = [t for t in range(0, 1536, step) if lo2 <= t <= hi2]
                if not c1:
                    ok1 = False
                if not c2:
                    ok2 = False
                t1s.append(c1[0] if c1 else None)
                t2s.append(c2[0] if c2 else None)
            print(f"  top {kbits} bits of v: T1_ok={ok1} {t1s[:8]}  |  T2_ok={ok2} {t2s[:8]}")


def sweep_svoboda_tung():
    """Analyze Svoboda-Tung prescaling M(d)*d = 2^K + eps across K and sparse M sets."""
    print("\n=== SVOBODA-TUNG PRESCALING SWEEP ===")
    ds = [257 + 2 * v for v in range(128)]
    for K in (10, 11, 12, 13, 14):
        target = 1 << K
        max_abs_eps = 0
        max_rel = 0.0
        ms = set()
        eps_vals = []
        for d in ds:
            m = round(target / d)
            eps = m * d - target
            ms.add(m)
            eps_vals.append(eps)
            max_abs_eps = max(max_abs_eps, abs(eps))
            max_rel = max(max_rel, abs(eps) / target)
        # Check radix-4 digit sets:
        # For q in {-a..a} with truncation/rounding:
        # Rounding (|r0| <= 0.5): needs rho <= (a + 0.5)/4, and 0.5 + a*Delta <= rho => Delta <= (a - 1.5)/(4*a)
        # Wait: for a=2: Delta <= 0.5/8 = 1/16 = 0.0625
        # For a=3: Delta <= 1.5/12 = 1/8 = 0.125
        eps_bits = (max_abs_eps).bit_length() + 1  # signed
        m_bits = max(ms).bit_length()
        print(f"  K={K:2d} (2^K={target:5d}): M in [{min(ms):2d},{max(ms):2d}] ({m_bits}b, {len(ms)} vals), "
              f"max|eps|={max_abs_eps:3d} ({eps_bits}b signed), max|delta|={max_rel:.5f}, "
              f"a=2 ok={max_rel <= 1/16}, a=3 ok={max_rel <= 1/8}")
        # Check minimal top bits of v needed to pick M keeping delta <= 1/16 or 1/8
        for kbits in range(0, 8):
            nb = 1 << kbits
            worst = 0.0
            for b in range(nb):
                v_lo = b << (7 - kbits)
                v_hi = ((b + 1) << (7 - kbits)) - 1
                sub_d = [257 + 2 * v for v in range(v_lo, v_hi + 1)]
                # optimal M for bucket minimizes max |M*d - 2^K|
                d_mid = 0.5 * (sub_d[0] + sub_d[-1])
                m_cands = range(max(1, int(target / sub_d[-1]) - 1), int(target / sub_d[0]) + 2)
                best_b = min(max(abs(m * d - target) / target for d in sub_d) for m in m_cands)
                worst = max(worst, best_b)
            if worst <= 1 / 8:
                print(f"      top {kbits} bits of v -> worst |delta| = {worst:.5f} (a=2:{worst<=1/16}, a=3:{worst<=1/8})")
                if worst <= 1 / 16:
                    break


if __name__ == "__main__":
    audit_fusion36()
    sweep_srt_pd_table()
    sweep_svoboda_tung()
