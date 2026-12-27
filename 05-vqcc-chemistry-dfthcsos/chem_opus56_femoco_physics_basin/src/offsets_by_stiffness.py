# SPDX-License-Identifier: Apache-2.0
"""Distance of each table's own relaxed optimum from its grid words, by stiffness.

Uniform rounding offsets have rms 1/sqrt(12) = 0.289 steps. Smaller values for stiff angles
mean the continuous basin itself is aligned with the grid.
"""
import femoco as f
import gn
import guard

import json
import sys

import numpy as np

ref = f.Ref()
out = {}
for name in sys.argv[1:]:
    tab = f.load_table(f.TABLES[name])
    z = np.load(guard.WORK / f"cont-{name}.npz")
    step = 2 * np.pi / 2 ** tab["brot"]
    prob = gn.Problem(ref, z["edges"])
    prob.value(z["theta"], z["w"], grad=True)
    H = prob.diagonal()[0].astype(float)
    # Compare rows as vectors first, so sign and branch conventions cannot matter.
    u0 = tab["u"].reshape(-1, f.N)
    th0 = f.angles_of(u0, z["edges"])
    u1 = gn.kern.frames(z["theta"], z["edges"], False)[0]
    th1 = f.angles_of(u1 * np.sign((u0 * u1).sum(1, keepdims=True)), z["edges"])
    d = (th1 - th0 + np.pi) % (2 * np.pi) - np.pi
    d /= step
    order = np.argsort(-H.ravel())
    cuts = [0, 512, 2048, 4096, 8192, 16384, 32768, len(order)]
    rows = []
    for a, b in zip(cuts, cuts[1:]):
        x = d.ravel()[order[a:b]]
        rows.append(dict(rank=[a, b], rms_steps=float(np.sqrt(np.mean(np.clip(x, -4, 4) ** 2))), median_abs=float(np.median(abs(x))), beyond_half=float((abs(x) > 0.5).mean())))
    out[name] = rows
    print(name, "stiffness rank: rms offset in steps (uniform = 0.289) | share beyond half a step")
    for r in rows:
        print(f"   {r['rank'][0]:6d}-{r['rank'][1]:6d}  {r['rms_steps']:7.3f}  {r['beyond_half']:6.3f}")
    print("   linear estimate sum H d^2:", round(1e3 * float(np.sqrt((H * (d * step) ** 2).sum())), 2), "mHa uncompensated", flush=True)
(guard.WORK / "offsets.json").write_text(json.dumps(out, indent=2))
