#!/usr/bin/env python3
"""Extract EXACT cfg_M H1 table h(T) from the circuit itself, then test F1=4 parity slot & m=6!"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
CFG = WORK / "v155_src/cfg/cfg_M.json"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import invsqrt_fc2_patch_h1c as H1C
import invsqrt_fw_fcpolrun as R
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC
from inv_i39_chicheck import chi

t0 = time.time()
for k_env, v_env in dict(
    R41_XT="MAIN", C1ADD="1", C1PRED="ctop", C1UNDO="1", C1MIX="1", C1CCZ="1", C1MIXBEST="1",
    FCGEN="7,3,0;9,3,1", R41_XC="DIV1", FXACCCAP="30", S5LEND="1",
    R55_NET=str(WORK / "v155_src/data/router.json"),
).items():
    os.environ[k_env] = v_env

F8m, Km, _ = R.load(str(SRC))
cfg_raw = json.loads(CFG.read_text())
cfg_raw["cap"] = 39
cfg_raw["fc2_src"] = str(SRC)
cfg_raw["h1c"]["cubprog"] = str(SRC / "cub_rot2e6e_acc.json")
cfg_raw["_fc18m9"] = str(WORK / "v155_src/m9form.json")
cfg = R.cfg_for(F8m, str(SRC), cfg_raw)
import invsqrt_fx_xc as XC
XC.apply(sys.modules["invsqrt_fc_arith"], cfg)

# Build just H1 stage with the exact same live count (31) and cap (39)!
c = Km.Circ(n_fixed=31)
c.cap = 39
c.narrow = True
c.cuccaro_fwd = True
c.blocks = {}
U_w = list(range(11, 31))
H1C.stage(F8m, c, U_w, cfg)
Tt = np.arange(-1024, 1024, dtype=np.int64)
y_in = Tt << 9
sim = Km.Sim(len(y_in), c.next + 2)
sim.set_word(U_w, y_in)
sim.run(c.ops)
U_out = sim.get_word(U_w, signed=True)
hn_exact = U_out - y_in
print(f"Extracted EXACT cfg_M H1 table in {time.time()-t0:.1f}s: range [{hn_exact.min()}, {hn_exact.max()}], odd={(hn_exact & 1).sum()}", flush=True)
np.savez(WORK / "htab_cfgM_exact.npz", h=hn_exact, T=Tt)

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n, k, Q, d, delta = F8.ref_chain(x, 7)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(U, d, k, N=26):
    Y = DC.main_trace(U, d)[0]
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k, N)
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

# Calibration: F1=5
_, q1, _ = DC.div_trace(delta << 5, d, 10, DC.S1)
_, P, _ = DC.div2_true(q1, d)
y5 = -((P + 1) >> 1)
T5 = y5 >> 9
mg5, conv5, req5 = lp_eval(y5 + hn_exact[T5 + 1024], d, k, 26)
print(f"CAL F1=5 (DC.S1, DC.S2, hn_exact): mg={mg5:.0f} conv={conv5} rot_eq={req5}", flush=True)

# Check F1=4 parity slot with hn_exact AND h_ideal!
yt = (Tt.astype(np.float64) + 0.5) * 512.0
h_ideal = np.round(RM.f_ideal(yt) - yt).astype(np.int64)

for cname, s1, s2 in [
    ("F1=4 r56",  [0, 0, 0, 0, 1, 2, 4, 5], [0, 0, 0, 0, 1, 3, 4, 5]),
    ("F1=4 lev1", [0, 0, 0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 2, 3, 4, 5]),
    ("F1=4 S1S2", [0, 0, 0, 2, 3, 4, 5, 6], [0, 0, 1, 2, 3, 4, 6, 6]),
]:
    _, q1, _ = DC.div_trace(delta << 4, d, 9, s1)
    _, P, _ = DC.div_trace(q1, d, 9, s2)
    y = -((P + 1) >> 1)
    T = y >> 8
    Tf_in = np.where(T < 0, ~T, T) & 1023
    z = (Tf_in >> 6) & 15
    for hname, htab in [("hn_exact", hn_exact), ("h_ideal", h_ideal)]:
        for par in (0, 1):
            t_bit = (T & 1) ^ par
            hnv = htab[T + 1024]
            for mname, huse in [("up(+b)", hnv + ((hnv ^ t_bit) & 1)), ("clr(-u+t)", (hnv & ~1) + t_bit)]:
                U = 2 * y + huse
                Ls = ((2 * y) & 511) + huse
                C = Ls >> 9
                Lpp = Ls & 511
                ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
                chi_bad = int((ch != (C >> 1)).sum())
                c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
                inj_ok = len(np.unique(U)) == len(np.unique(y))
                mg, conv, req = lp_eval(U, d, k, 26)
                req_s = f"{req:.2f}" if req else "FAIL"
                print(f"  {cname:9s} {hname:8s} par={par} {mname:9s}: chi={chi_bad} c0={c0_bad} inj={inj_ok} mg={mg:11.0f} rot_eq={req_s}", flush=True)
