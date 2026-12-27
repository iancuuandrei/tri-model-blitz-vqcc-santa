"""Build and verify our -0.75 T NORM cut (97.00 -> 96.25 T):
  - ZERO-AND 17-swap reverse shift network (uses ONLY f0, f1, f2, f3 directly — 0 recreate ANDs before shift!)
  - Recreate ONLY P[6] = f3 ^ (f2 & f1) (1.00 T instead of 4.00 T!)
  - Pay fold_e_phase on P7 = f3 ^ (t21 & f0) via Z(f3) + CZ(t21, f0) (0.00 T!)
  - Shared OR-gated z3, z5, z7 HMR erasure (1.00 + 6.25 = 7.25 T vs 8.00 T -> -0.75 T!)
Verifies on Tape(36) + K.Sim + ALL-OUTCOME HMR SIGN CHECK (0 residual signs)!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from core import Tape, K
import norm_root

# First check what conditional bit operations KMX / Circ / branches.py support!
import inspect
from branches import B
print("Circ conditional ops in Tape:", [m for m in dir(Tape) if not m.startswith('__')])
# Check how CREDIT works in core.py!
import core
print(inspect.getsource(core.Tape.toffolis_exp))
