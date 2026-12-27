#!/usr/bin/env python3
"""Check MAIN restclr (how many rest wires clear!), R25 chain at m=6, and MAIN Toffoli count at m=6 cap=36."""
import os, sys, numpy as np
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools\v155_src\srcM")
sys.path.append(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools\v155_src\tools")
import invsqrt_fc_g8 as F8, invsqrt_fc_kit as K, invsqrt_fc2_patch_norm as PN

F8.a_top = lambda cfg: {6: 12, 7: 10, 8: 8}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))
cfg = dict(fc2=["norm"], norm_odd10=1, norm_p1free=1, norm_debt=1, norm_code8=1,
           narrow=1, opt=1, nocorr=1, hx=0, fe=0, tk=0, c2=0,
           m=6, F1=5, cap=36, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5],
           bt=5, br=5, top0=1, restclr=1)
PN.apply(F8, cfg)
rel = F8.relations(cfg)
print("F1=5 m=6 relations:")
for k, v in rel.items():
    print(f"  {k}: { {p: (len(r[0]) if r else None) for p, r in v.items()} }")

# Also check R_25 = 125 - 6v + u' at m=6 for all v in 0..63, u' in -4..3!
print("\nChecking R_25 = 125 - 6v + u' bit chain at m=6:")
vs = np.arange(64)
us = np.arange(-4, 4)
V, Up = np.meshgrid(vs, us, indexing="ij")
V = V.ravel(); Up = Up.ravel()
R25 = 125 - 6 * V + Up
print(f"  R25 range: [{R25.min()}, {R25.max()}] (9-bit signed is [-256, 255]!! WAIT: min={R25.min()}!)")
# Check actual R_25 range over ALL 3,133,452 legal inputs!!
x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
import r37_inv_40_model as RM, r54_inv_tail_dc as DC
_, q1, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P, _ = DC.div_trace(q1, d6, 11, [0,0,0,1,2,3,4])
y6 = -((P + 1) >> 1)
T6 = y6 >> 6
U6 = 2 * y6 + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)
N = (np.int64(1) << 34) + (U6 << 7)
R26 = N - (d6 << 26)
print(f"  Actual R26 >= 0? {(R26 >= 0).all()}, R26>>25 range: [{(R26>>25).min()}, {(R26>>25).max()}]")
R25_real = R26 - (d6 << 25)
print(f"  Actual R25>>25 range: [{(R25_real>>25).min()}, {(R25_real>>25).max()}]")
u_real = U6 >> 18
print(f"  Actual u'=U>>18 range: [{u_real.min()}, {u_real.max()}], at v=63: u' in [{u_real[v6==63].min()}, {u_real[v6==63].max()}]")
print(f"  Actual 125-6v+u' range: [{(125-6*v6+u_real).min()}, {(125-6*v6+u_real).max()}]")
