# SPDX-License-Identifier: Apache-2.0
"""Verify div1_m7_opt standalone + audit DIV2 / FIVE / LIFT / RECOVER exact costs."""
import sys, random
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")

from core import Tape, NW, K
from front import front_start, div1, div2
from scale import saturate
from folded import h1, correction
from bm import mainstage
from endpoint import endpoint
from oracle import config
from build import simplify
from clifford import reduce_circuit
from div1_m7_opt import div1_opt
import audit_cost

coeff = config("root")
coeff.setdefault("complement", False)

def run_full_with_div1(fn_div1, **kw):
    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start(c)
    D = fn_div1(c, d, v, **kw) if kw else fn_div1(c, d, v)
    F = saturate(c, F, D, v)
    P = div2(c, D, v)
    U = h1(c, P)
    reg, finish = mainstage(c, U, v, F, coeff)
    undo = c.rev(c.ops)
    endpoint(c, F, v, reg, coeff)
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, stages

print("=== 1. AUDIT REFERENCE vs div1_opt(au=15,16,17) ===")
def st_dict(st):
    return {r[0]: (r[1], r[2]) for r in st} if isinstance(st, list) else st

c_ref, st_ref_raw = run_full_with_div1(div1)
print("REF stages raw:", st_ref_raw[:3])
st_ref = {r[0]: (r[1], r[2]) for r in st_ref_raw}
for k, v in st_ref.items():
    print(f"  {k:10s}: fwd={v[0]:6.2f} rev={v[1]:6.2f} tot={v[0]+v[1]:6.2f}")
print(f"  REF raw estimate = {c_ref.toffolis_exp():.2f} T")

c_opt15, st_15_raw = run_full_with_div1(div1_opt, adapt_upto=15)
st_15 = st_dict(st_15_raw)
print("\nOPT15 DIV1 stages:")
for k in ("DIV1", "DIV1_LOW", "FOLD_K", "DIV2", "DIV2_LOW", "FIVE", "LIFT", "RECOVER"):
    if k in st_15:
        v = st_15[k]
        r = st_ref[k]
        print(f"  {k:10s}: fwd={v[0]:6.2f} rev={v[1]:6.2f} tot={v[0]+v[1]:6.2f} (d={v[0]+v[1]-r[0]-r[1]:+.2f})")
print(f"  OPT15 raw estimate = {c_opt15.toffolis_exp():.2f} T (d vs raw ref = {c_opt15.toffolis_exp()-c_ref.toffolis_exp():+.2f} T)")

for au in (16, 17):
    c_au, st_au_raw = run_full_with_div1(div1_opt, adapt_upto=au)
    st_au = st_dict(st_au_raw)
    d1 = st_au["DIV1"][0] + st_au["DIV1"][1] + st_au["DIV1_LOW"][0] + st_au["DIV1_LOW"][1]
    d1_15 = st_15["DIV1"][0] + st_15["DIV1"][1] + st_15["DIV1_LOW"][0] + st_15["DIV1_LOW"][1]
    print(f"  OPT au={au}: DIV1+LOW = {d1:.2f} T (d vs au=15 = {d1-d1_15:+.2f} T, raw total = {c_au.toffolis_exp():.2f} T)")

print("\n=== 2. VECTORIZED K.Sim TEST OF div1_opt(au=15) ACROSS 4096 INPUTS x 3 SEEDS ===")
rng = np.random.default_rng(42)
x = np.concatenate([np.arange(1, 513, dtype=np.int64), rng.integers(513, 3133453, 3584, dtype=np.int64)])
s_ref = K.Sim(len(x), 36)
s_ref.set_word(range(22), x)
s_ref.run(c_ref.ops)
for seed in (0, 1, 2):
    # Randomize HMR outcomes by setting s.rng if supported, else check K.Sim signature
    s_opt = K.Sim(len(x), 36)
    s_opt.set_word(range(22), x)
    if seed > 0:
        s_opt.rng = np.random.default_rng(100 + seed)
    start = s_opt.q.copy()
    s_opt.run(c_opt15.ops)
    q_err = int(np.sum(s_opt.q != start))
    sgn_err = int(np.sum(s_opt.sign != s_ref.sign))
    ang_err = int(np.sum((s_opt.ang + (s_opt.sign.astype(np.uint64)<<63)) != (s_ref.ang + (s_ref.sign.astype(np.uint64)<<63))))
    print(f"  seed={seed}: q_err={q_err}, phase_total_err={ang_err}")

print("\n=== 3. DIV2 & FIVE ROW-BY-ROW DETAIL ===")
print("DIV2 rows:")
for idx, r in enumerate(c_ref.rows):
    if r[0] == "DIV2":
        print(f"  row {idx:2d}: L={len(r[1]):2d} C_fwd={r[4]} C_rev={r[5]} fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f}")

print("FIVE rows:")
for idx, r in enumerate(c_ref.rows):
    if r[0] == "FIVE":
        print(f"  row {idx:2d}: L={len(r[1]):2d} C_fwd={r[4]} C_rev={r[5]} fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f}")

print("\n=== 4. correction() CUBIC VALUES & NW.game_add COST TABLE ===")
corr = correction()
print("correction() keys:", list(corr.keys()) if isinstance(corr, dict) else type(corr))
if isinstance(corr, dict):
    for k, v in corr.items():
        if k in ("cubic", "low", "const", "shift", "cmin", "cmax", "bias", "table"):
            print(f"  {k}: {v}")
        elif hasattr(v, "__len__") and len(v) <= 20:
            print(f"  {k}: {v}")

print("\nNW.game_add cost table (L carries, C clean wires, with top_phase=None vs top_phase=bit):")
for L in (5, 6, 7, 8):
    line = f"  L={L} (normal): "
    for C in range(2, 9):
        c_t = Tape(L + C + 5)
        sw = c_t.alloc(L)
        tw = c_t.alloc(L)
        cin = c_t.alloc(1)[0]
        extra = len(c_t.free) - C
        if extra > 0: c_t.alloc(extra)
        try:
            NW.game_add(c_t, sw, tw, cin, {}, C)
            line += f"C={C}:{c_t.toffolis_exp():.2f} "
        except Exception as e:
            line += f"C={C}:ERR "
    print(line)
