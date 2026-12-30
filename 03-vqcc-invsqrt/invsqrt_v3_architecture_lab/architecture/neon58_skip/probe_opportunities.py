#!/usr/bin/env python3
"""Deep diagnostic probe across fusion36 for skip-carry, free affine factors,
adjacent measurement debts, and cross-row shortcuts."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from build import make, simplify
from oracle import config

coef = config("root")
coef.setdefault("complement", False)
c, data = make(coef, "root")

# 1. Map every line of simplified parent.kmx back to stage & direction, and inspect the 6 affine_rewrites
plain = K.kmx_text(c, list(range(22))).splitlines()
# Replicate ledger.py tagging
stages = c.tags
end = stages[-1][0]
undo = c.rev(c.ops[:end])
fwd = c.ops[:-len(undo)]
taglist = []
for (i, key, _), (j, _, _) in zip(stages, stages[1:] + [(len(fwd), "E", 0)]):
    taglist.append((key, fwd[i:j]))
rev = [(k, c.rev(ops)) for k, ops in reversed(taglist[:-1])]

def expanded(ops):
    return sum(0 if o[0] in ("BBEG", "BEND", "CBEG", "CEND") else
               2 if o[0] in ("ANDE", "CREDIT") else 4 if o[0] == "CANDE" else 1 for o in ops)

tags = [("header", "")] * 23
for k, ops in taglist:
    tags.extend([(k, "fwd")] * expanded(ops))
for k, ops in rev:
    tags.extend([(k, "rev")] * expanded(ops))

class Tagged(str):
    def __new__(cls, v, st):
        x = super().__new__(cls, v)
        x.stage = st
        return x

lines = [Tagged(s, k) for s, k in zip(plain, tags)]
while True:
    z = simplify(lines)
    if len(z) == len(lines):
        break
    lines = z

from affine_erase import find
hits = find(lines)
print("=== 6 AFFINE REWRITES WITH CONTEXT ===")
for idx, (kind, taps, line) in sorted(hits.items()):
    print(f"  line {idx} [{lines[idx].stage}] {kind} taps={taps} :: {line}")
    for off in range(-4, 5):
        if 0 <= idx + off < len(lines):
            mark = ">>>" if off == 0 else "   "
            print(f"    {mark} {idx+off}: {lines[idx+off]}")

# 2. Exact breakdown of DIV1 reverse, FIVE, LIFT, BM_HEAD, BM, BM_TAIL
print("\n=== EXACT STAGE-BY-STAGE BREAKDOWN OF REVERSE OPS ===")
for k, ops in rev:
    tot = c.toffolis_exp(ops)
    n_ccx = sum(1 for o in ops if o[0] in ("CCX", "ANDC"))
    n_cswap = sum(1 for o in ops if o[0] == "CSWAP")
    n_candc = sum(1 for o in ops if o[0] == "CANDC")
    n_ccz = sum(1 for o in ops if o[0] == "CCZ")
    n_hmr = sum(1 for o in ops if o[0] == "HMR")
    n_cred = sum(1 for o in ops if o[0] == "CREDIT")
    n_bst0 = sum(1 for o in ops if o[0] == "BST0")
    print(f"  {k:10s}: rev_T={tot:6.2f}  CCX/ANDC={n_ccx:3d} CSWAP={n_cswap:2d} CANDC={n_candc:2d} CCZ={n_ccz:2d} HMR={n_hmr:3d} CRED={n_cred:2d} BST0={n_bst0:2d}")

# 3. Check DIV1 breakdown per block!
print("\n=== DIV1 REVERSE BLOCKS ===")
for nm, ops in rev:
    if nm != "DIV1":
        continue
    # Break by c.rows for DIV1
    div1_rows = [r for r in c.rows if r[0] == "DIV1"]
    s_f = sum(r[6] for r in div1_rows)
    s_r = sum(r[7] for r in div1_rows)
    print(f"  DIV1 c.rows count={len(div1_rows)}, sum_fwd={s_f:.2f}, sum_rev={s_r:.2f}, total_DIV1_fwd={c.toffolis_exp(dict(taglist)['DIV1']):.2f}, total_DIV1_rev={c.toffolis_exp(ops):.2f}")
    print(f"  Unaccounted (restore_bundle = j=14..17 + DIV1_LOW): fwd={c.toffolis_exp(dict(taglist)['DIV1'])-s_f:.2f}, rev={c.toffolis_exp(ops)-s_r:.2f}")

# 4. Check what happens to affine_rewrites if pay2 IS enabled on DIV1!
print("\n=== TEST: ENABLE pay2 IN DIV1 ===")
# Test by checking DIV1 candc/ccz counts and affine_rewrites
orig_game_add = NW.game_add
# Check line 587 of invsqrt_fc_narrow.py: DIV1 wasn't in the pay2 whitelist.
# Let's check which blocks in DIV1 have need >= 1 where pay2 would fire!
for idx, r in enumerate(c.rows):
    if r[0] == "DIV1":
        st, tgt, src, cin, ffree, rC, fT, rT = r
        F = NW.free_prefix(src, len(tgt), cin)
        L = max(0, len(tgt) - 2 - F)
        mv, pc = NW.plan(L, rC)
        print(f"  DIV1 row #{idx:2d}: n={len(tgt):2d} L={L:2d} C={rC:2d} fT={fT:5.2f} rT={rT:5.2f} plan_cost={pc:.2f} mv_ghosts={[m for m in mv if m[0]=='ghost']}")

# 5. Inspect DIV1 j=7..13 src/tgt patterns (looking for repeated wires, affine factors, constant bits!)
print("\n=== ALL UNIQUE (stage, n, F, L, C, cin_type, src_pattern) IN c.rows ===")
for idx, r in enumerate(c.rows):
    st, tgt, src, cin, ffree, rC, fT, rT = r
    if rT > fT or st in ("FIVE", "LIFT", "DIV1", "BM", "BM_TAIL"):
        # Check if src has repeated wires or constants
        non_int = [(i, x) for i, x in enumerate(src) if not isinstance(x, int)]
        ws = [x for x in src if isinstance(x, int)]
        reps = len(ws) != len(set(ws))
        if rT > fT or reps:
            print(f"  #{idx:2d} [{st:7s}] n={len(tgt):2d} L={len(tgt)-2-NW.free_prefix(src,len(tgt),cin):2d} C={rC} cin={str(cin):4s} fT={fT:5.2f} rT={rT:5.2f} ovh={rT-fT:+5.2f} non_int={non_int} reps={reps}")
