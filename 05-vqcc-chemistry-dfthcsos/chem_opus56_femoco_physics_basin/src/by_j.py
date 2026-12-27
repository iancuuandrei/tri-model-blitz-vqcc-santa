# SPDX-License-Identifier: Apache-2.0
"""Best model score at a total error of 20 mHa for every J, over all shapes and inside the measured B >= 95 family (brot 7)."""
import guard
import pareto as p

import json
import math

import numpy as np

floor, _ = p.fit_floor()
rounding = p.fit_rounding()
ib = p.BROT.index(7)
cont = floor(p.Rg, p.Bg, p.Cg)
err = np.sqrt(cont**2 + (p.LONG * rounding(p.Rg * p.Bg)) ** 2)
rows = []
for family, ok in (("all", np.ones(err.shape, bool)), ("B >= 95", p.Bg >= 95)):
    for eta in (1.2, 1.5):
        for J in range(4, 11):
            Q = p.qubits(ib, J)
            load = eta * math.ceil(75 / J) * p.bound(p.A, J * 7)
            S = np.where(ok & p.OK[ib] & (err <= 20), p.LAM * Q * (p.T[ib] + 2 * load) / 1e6, np.inf)
            i = np.unravel_index(np.argmin(S), S.shape)
            rows.append(dict(family=family, loader_over_bound=eta, J=J, loaders=math.ceil(75 / J), R=int(p.Rg[i]), B=int(p.Bg[i]), C=int(p.Cg[i]), Q=int(Q[i]), T_heur=int(p.T[ib][i]),
                             loader_ccx=round(float(load[i])), score_M=round(float(S[i]), 1), continuous_mHa=round(float(cont[i]), 2), error_mHa=round(float(err[i]), 2)))
            print(rows[-1])
(guard.WORK / "by_j.json").write_text(json.dumps(rows, indent=1))
