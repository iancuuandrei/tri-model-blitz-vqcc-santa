"""Scratch Exp 5c: Row-by-row cost audit of DD7 (r1=0/6/7, r2=3, last_carry_only) DIV1 + DIV2!
Shows exact (n, L, C, fwd, rev, diff=rev-fwd) for EVERY row so we can see every single ghost or wasted T!
"""
import sys, importlib.util
from pathlib import Path
W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(WS))

from core import Tape, NW, norm_root, root
from scratch.exp5b_dd7_div_compress import divider_opt, patch_nw_with_pebble11

patch_nw_with_pebble11(True)
c = Tape(36)
X = list(range(22))
c.tag('NORM'); F = norm_root.st_norm(c, X)
c.tag('ROOT'); root.st_root(c, X, 7)
c.tag('CENTRE'); root.st_centre(c, X, 7)
delta, v = X[:15], X[15:]
c.tag('DIV1')
ext = c.alloc()[0]; c.cx(delta[-1], ext)
D = divider_opt(c, delta + [ext], v, 5, 5, 18, rule=7, last_carry_only=True, undo_first_row=False)
c.flip(D)
c.tag('DIV2')
P = divider_opt(c, D, v, 8, 2, 18, rule=3, last_carry_only=True, undo_first_row=False)

for nm, _, pk, f, b in c.summary():
    print(f"STAGE {nm:10s}: fwd={f:6.2f} rev={b:6.2f} tot={f+b:6.2f} peak={pk}")

print("\nROW BREAKDOWN (only DIV1 & DIV2):")
for idx, (tag, tgt, src, cin, f0, C, fwd, rev) in enumerate(c.rows):
    if tag not in ("DIV1", "DIV2"): continue
    n = len(tgt)
    L = max(0, n - 2 - NW.free_prefix(src, n, cin))
    extra = rev - fwd
    if True:
        print(f"  {tag:4s} #{idx:2d}: n={n:2d} L={L:2d} C={C:2d} | fwd={fwd:5.2f} rev={rev:5.2f} ghost={extra:+5.2f} tot={fwd+rev:5.2f}")
