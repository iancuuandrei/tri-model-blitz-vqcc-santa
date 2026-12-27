# SPDX-License-Identifier: Apache-2.0
"""How many bits per angle does 20 mHa need, and what loader cost does that allow?

Bits: every angle gets its own precision b_k (0 = not loaded, angle set to zero), chosen to minimize the
total number of bits at the allowed rounding error. Error of angle k: step^2 / 12 * price_k with
step = pi / 2^b in the gauge cos >= 0, or theta_k^2 * price_k when it is not loaded. Prices follow the
measured power law, scaled per shape so that uniform 7-bit words reproduce the measured rounding part.
Loader: a circuit with t ANDs, n address bits and m outputs is one of at most 2^(t^2 + (2 n + m) t + ...)
functions, so loading I bits needs t^2 + (2 n + m) t >= I. This is a floor for generic tables, not a design.
"""
import femoco as f
import guard

import csv
import math

import numpy as np

import cliffs

H0, POW = 2.6e-8, 0.615
LAM = 46.786180
tree = np.load(guard.WORK / "tree-default.npy")
# measured 7-bit rounding part (mHa) in the short locking runs; None = scale from the row count
MEAS = {"15_127_28": 12.731, "11_127_37": 17.833}
rows = []
for name in ("9_127_45", "9_127_40", "10_127_41", "11_127_37", "12_127_36", "13_127_33", "15_127_28"):
    R, B, C = map(int, name.split("_"))
    z = np.load(guard.WORK / f"fit-{name}.npz")
    u, s, cont = z["u"], z["s"], 1e3 * float(z["e2"])
    H = (f.amplitudes(u, tree) ** 2 * 4 * s[:, None] ** 2).ravel()
    th = f.angles_of(u, tree).ravel()
    th = np.abs((th + np.pi / 2) % np.pi - np.pi / 2)
    p = H / (1 + (H / H0) ** (1 - POW))
    quant = MEAS.get(name) or 19.385 * (R * B / 1143) ** -0.823
    p *= quant**2 * 1e-6 / ((np.pi / 64) ** 2 / 12 * p.sum())
    D = 20.0**2 - cont**2
    b = np.arange(0, 11)
    cost = np.empty((len(b), len(p)))
    cost[0] = th**2 * p * 1e6
    for x in b[1:]:
        cost[x] = (np.pi / 2.0**x) ** 2 / 12 * p * 1e6
    lo, hi = -40.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        k = np.argmin(cost + 2.0**mid * b[:, None], axis=0)
        tot = cost[k, np.arange(len(p))].sum()
        lo, hi = (mid, hi) if tot < D else (lo, mid)
    bits = float(k.sum())
    n = math.ceil(math.log2(76 + R * B))
    out = dict(shape=name.replace("_", ","), continuous=cont, rounding_7bit=quant, allowed=math.sqrt(D), bits_per_angle=bits / len(p), not_loaded=float((k == 0).mean()))
    for J in (5, 10):
        K = math.ceil(75 / J)
        info = (bits + 76 * 75 * 6) / K  # one-body rows at six active bits
        q = 2 * n + 7 * J
        t = (-q + math.sqrt(q * q + 4 * info)) / 2
        Q, T = cliffs.at(R, B, C, 7, J)
        uni = (-q + math.sqrt(q * q + 4 * (76 + R * B) * 75 * 6 / K)) / 2
        out.update({f"J{J}_ccx_floor": K * t, f"J{J}_ccx_uniform": K * uni, f"J{J}_score_floor_M": LAM * Q * (T + 2 * K * t) / 1e6, f"J{J}_budget_200M": (200e6 / (LAM * Q) - T) / 2})
    rows.append(out)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
with open(guard.WORK / "rate_floor.csv", "w", newline="") as h:
    o = csv.DictWriter(h, rows[0].keys())
    o.writeheader()
    o.writerows(rows)
