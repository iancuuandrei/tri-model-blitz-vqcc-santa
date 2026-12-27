"""Paradigm 4: octave-adaptive precision, Clifford/T coarse bits and phase additivity,
priced exactly.  All statements are checked on the 3,133,452 legal inputs.
"""
import json, math
import numpy as np
import common

xs = common.all_x()
L, f = common.normalise(xs)
tgt, tol = common.reference()
e = L >> 1
out = {}

# 1. dyadic grid floor: round the exact target to a 2^-B turn grid (best possible word)
grid = {}
for B in range(32, 38):
    sh = np.uint64(64 - B)
    theta = ((tgt + (np.uint64(1) << (sh - np.uint64(1)))) >> sh) << sh
    m, wx, ratio = common.margin_units(theta, tgt, tol)
    nrot = B - 3
    grid[B] = dict(n_rot=nrot, margin=m, ratio=ratio, c_rot=common.rot_toffoli_eq(nrot, m, 0))
    print(f"grid 2^-{B}: n_rot={nrot} ratio={ratio:.4f} margin={m:.3e} C_rot={grid[B]['c_rot']:.2f}")
out["dyadic_grid"] = grid

# 2. per octave: inputs, tolerance, mantissa bits really needed
octs = {}
print("\n e   inputs      tol(min) units   mantissa bits needed (round-to-nearest, any margin>0)")
for k in range(11):
    sel = e == k
    g = common.mantissa(L[sel], f[sel])
    tg, tl = tgt[sel], tol[sel]
    need = None
    for Br in range(20, 30):
        Rw = np.floor(g * 2.0 ** Br + 0.5).astype(np.int64)
        theta = Rw.astype(np.uint64) << np.uint64(64 - Br - k)
        m, _, _ = common.margin_units(theta, tg, tl)
        if m > 0:
            need = Br
            break
    octs[k] = dict(inputs=int(sel.sum()), tol_min=int(tl.min()), mantissa_bits=need,
                   finest_weight=k + need)
    print(f"{k:2d} {int(sel.sum()):9d} {int(tl.min()):14d}   {need}  (finest weight 2^-{k + need})")
out["octaves"] = octs
out["rotations_without_router"] = sum(max(0, v["mantissa_bits"] - max(0, 3 - k)) for k, v in octs.items())
print("rotations if every octave had its own angle set (no exponent router):",
      out["rotations_without_router"])

# 3. marginal price of a rotation versus an adder bit
tolmax = float(tol[-1])
marg = {}
for frac in (1.0, 0.5, 0.2, 0.1):
    c32 = common.rot_toffoli_eq(32, frac * tolmax)
    c33 = common.rot_toffoli_eq(33, frac * tolmax)
    marg[frac] = dict(c32=c32, c33=c33, marginal=c33 - c32)
    print(f"margin {frac:.1f} tol(x_max): C_rot(32)={c32:.2f}  one more rotation costs {c33 - c32:.2f} Toffoli-eq")
out["rotation_marginal"] = marg
out["adder_bit_round_trip"] = 2.0
out["phase_additivity_break_even"] = (
    "Kicking a w-bit term on its own costs w rotations (>= 6.8 Toffoli-eq each) and saves at most "
    "the adder that would merge it: 2 Toffolis per bit round trip.  Splitting only pays when the "
    "merge costs more than ~3.4 Toffolis per bit and direction.")

# 4. what a target score demands
req = {}
print("\n target   Q:  T allowed (C_rot = 225)   core allowed after NORM+END (209.8)")
for target in (58000, 52000, 50000, 45000, 40000):
    req[target] = {}
    for Q in (30, 32, 34, 36, 40, 44, 48, 53):
        T = target / Q - 225.0
        req[target][Q] = dict(T=T, core=T - common.NORM_CREDIT - common.END_CREDIT)
    print(target, {Q: (round(v["T"]), round(v["core"])) for Q, v in req[target].items()})
out["requirements"] = req
json.dump(out, open("exp6_phase_economics.json", "w"), indent=1, default=float)
