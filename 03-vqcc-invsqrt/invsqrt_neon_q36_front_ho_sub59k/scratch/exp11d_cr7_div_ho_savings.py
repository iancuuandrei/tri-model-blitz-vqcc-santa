"""Scratch Exp 11d: Quick exact Tape(36) audit of Branch A (#44 CR7) optimizations!
Checks:
  1. #44 baseline stage breakdown
  2. + pebble11.path(L, C) integrated into core.py (hits LIFT L=9,C=3 and any DIV1/DIV2/MAIN/HO rows!)
  3. + NORM P[3] identity (-0.50 T)
  4. Check exact DIV1 + DIV2 row costs of #44 CR7 so we see if CR7 has any hidden >= 20 T wins!
"""
import sys
from pathlib import Path
W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(WS))

from core import Tape, NW
import build as b44
from oracle import config
from scratch.exp5b_dd7_div_compress import patch_nw_with_pebble11

coef = config('root')
for use_p11 in (False, True):
    patch_nw_with_pebble11(use_p11)
    c, data = b44.make(coef, 'root')
    print(f"=== #44 CR7 pebble11={use_p11} | raw_est={data['estimate']:.3f} ===")
    for nm, _, pk, f, b in data['stages']:
        if nm in ("NORM", "ROOT", "CENTRE", "DIV1", "DIV1_LOW", "DIV2", "DIV2_LOW", "FIVE", "LIFT", "RECOVER", "MAIN"):
            print(f"  {nm:10s}: fwd={f:6.2f} rev={b:6.2f} tot={f+b:6.2f} peak={pk}")
    if not use_p11:
        print("\n  #44 CR7 DIV1 + DIV2 + FIVE + LIFT ghost audit:")
        for tag in ("DIV1", "DIV2", "FIVE", "LIFT"):
            rows = [r for r in c.rows if r[0] == tag]
            tot_f = sum(r[6] for r in rows); tot_b = sum(r[7] for r in rows)
            print(f"    {tag:6s}: {len(rows):2d} rows, fwd={tot_f:6.2f}, rev={tot_b:6.2f}, ghost_premium={tot_b-tot_f:+6.2f}")
            for r in rows:
                n = len(r[1]); L = max(0, n - 2 - NW.free_prefix(r[2], n, r[3])); C = r[5]
                if r[7] - r[6] > 0.5:
                    print(f"      n={n:2d} L={L:2d} C={C:2d} fwd={r[6]:5.2f} rev={r[7]:5.2f} ghost={r[7]-r[6]:+5.2f}")
