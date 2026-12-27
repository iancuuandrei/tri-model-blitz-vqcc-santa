# SPDX-License-Identifier: Apache-2.0
"""Global Pareto table over (R, B, C, brot, J).

Exact parts     Q_total and the Toffolis outside the angle loaders, from the unmodified SpinFreeData_V1
                (sweep_raw.npz holds one official call per grid point).
Model parts     loader Toffolis = eta * ceil(75 / J) * counting bound per loader (eta: 1.2 is the public
                planted table, 1.5 the best unplanted ones), and the two-body error of a shape:
                error^2 = Eckart-Young tail(R C)^2 + THC part^2 + rounding part^2,
                fitted to measured cold fits and measured 7-bit locking runs. The model is only used to
                rank shapes that were not measured; its residuals are printed.
"""
import guard

import csv
import json
import math

import numpy as np

N, CAP = 76, 128
LAM_FLOOR, LAM = 46.786180, 46.87  # proven floor; value reached by good tables
LONG = 14.556 / 17.833  # rounding part of (11,127,37): two passes, 26,159 products, against one short pass, 3,147
f = np.load(guard.WORK / "sweep_raw.npz")
G = f["grid"].astype(np.int64)
BROT, RS, BS, CS = (list(map(int, f[k])) for k in ("brot", "R", "B", "C"))
Rg, Bg, Cg = np.meshgrid(RS, BS, CS, indexing="ij")
A = N + Rg * Bg
SEL = np.ceil(np.log2(A)).astype(int)
T = G[..., 0] + G[..., 1] + G[..., 2]
OK = G[..., 0] >= 0

ev = np.load(guard.WORK / "eigval.npy")
pos = np.sort(ev.clip(0))[::-1]
tail = np.sqrt(np.maximum(np.sum(ev**2) - np.cumsum(pos**2), 0)) * 1e3
EY = lambda K: tail[np.minimum(np.asarray(K), len(tail)) - 1]

# Cold continuous fits (mHa): #48's release table and this study's (9,127,48).
CONT = {(9, 127, 45): 15.211, (9, 127, 40): 17.790, (10, 127, 41): 13.790, (11, 127, 37): 13.162, (12, 127, 36): 11.430,
        (13, 127, 33): 10.480, (15, 127, 28): 9.898, (9, 105, 45): 22.250, (10, 94, 42): 24.180, (12, 79, 35): 28.860,
        (13, 72, 32): 32.020, (14, 67, 30): 33.540, (15, 63, 30): 33.780, (15, 63, 28): 35.310, (9, 127, 48): 13.130}


def qubits(ib, J):
    ang = np.maximum(0, CAP - SEL - J * BROT[ib])
    return G[ib, ..., 3] + J * BROT[ib] + np.maximum(np.maximum(G[ib, ..., 4], G[ib, ..., 5]), ang)


def bound(a, m):
    n = np.ceil(np.log2(a))
    b = 2 * n + m
    return (-b + np.sqrt(b * b + 4 * np.maximum(0.0, (a - n - 1) * m))) / 2


def fit_floor():
    k = np.array(list(CONT))
    y = np.log(np.array(list(CONT.values())) ** 2 - EY(k[:, 0] * k[:, 2]) ** 2) / 2
    X = np.c_[np.ones(len(k)), np.log(k[:, 0]), np.log(k[:, 1]), np.log(k[:, 2])]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    model = lambda R, B, C: np.sqrt(EY(R * C) ** 2 + np.exp(2 * (c[0] + c[1] * np.log(R) + c[2] * np.log(B) + c[3] * np.log(C))))
    got = model(k[:, 0], k[:, 1], k[:, 2])
    print("THC part = exp(%.3f) R^%.3f B^%.3f C^%.3f mHa" % tuple(c))
    print("fit of the measured floors, relative error:", {tuple(map(int, a)): round(float(g / v - 1), 3) for a, g, v in zip(k, got, CONT.values())})
    return model, c


def fit_rounding():
    """7-bit rounding part against the number of rows R B at equal solver effort (about 3,100 products)."""
    pts = []
    for line in open(guard.WORK / "progressive.jsonl"):
        r = json.loads(line)
        if r["brot"] == 7 and r["first"] == 1024 and r.get("pool", 1) == 1 and (r["solution"], r["tree"]) in {
                ("cold43", "pow-pooled"), ("f15_127_28", "own"), ("f11_127_37", "pow-pooled"), ("f10_127_41", "pow-pooled"), ("f12_127_36", "pow-pooled"), ("f9_127_45", "pow-pooled")}:
            RB = {"cold43": 9 * 127}.get(r["solution"]) or int(np.prod([int(x) for x in r["solution"][1:].split("_")[:2]]))
            pts.append((r["solution"], RB, 1e3 * r["quantization_part"]))
    x, y = np.log([p[1] for p in pts]), np.log([p[2] for p in pts])
    if len(pts) > 1:
        s, c = np.polyfit(x, y, 1)
    else:
        s, c = -0.9, y[0] + 0.9 * x[0]
    print("measured rounding parts:", [(p[0], p[1], round(p[2], 2), round(float(np.exp(c + s * np.log(p[1]))), 2)) for p in pts], f"model ~ (R B)^{s:.2f}")
    return lambda RB: np.exp(c + s * np.log(RB))


def main():
    floor, coef = fit_floor()
    rounding = fit_rounding()
    cont = floor(Rg, Bg, Cg)
    K = Rg * Cg
    rows = []
    for ib, b in enumerate(BROT):
        part = rounding(Rg * Bg) * 2.0 ** (7 - b)
        err, late = np.sqrt(cont**2 + part**2), np.sqrt(cont**2 + (LONG * part) ** 2)
        for J in range(4, 11):
            Q = qubits(ib, J)
            ld = math.ceil(75 / J) * bound(A, J * b)
            for eta in (1.2, 1.5):
                S = LAM * Q * (T[ib] + 2 * eta * ld) / 1e6
                for gate, ok in (("none", np.ones(S.shape, bool)), ("rank", EY(K) <= 20.0), ("continuous", cont <= 20.0), ("rounded, short pass", err <= 20.0), ("rounded, two passes", late <= 20.0)):
                    m = np.where(ok & OK[ib], S, np.inf)
                    i = np.unravel_index(np.argmin(m), m.shape)
                    if np.isfinite(m[i]):
                        rows.append(dict(brot=b, J=J, eta=eta, gate=gate, R=int(Rg[i]), B=int(Bg[i]), C=int(Cg[i]), A=int(A[i]), RC=int(K[i]), Q=int(Q[i]), T_heur=int(T[ib][i]),
                                         loader_ccx=float(eta * ld[i]), score_M=float(S[i]), rank_floor=float(EY(K[i])), continuous=float(cont[i]), rounded=float(err[i]), rounded_long=float(late[i])))
    with open(guard.WORK / "pareto_best.csv", "w", newline="") as h:
        o = csv.DictWriter(h, rows[0].keys())
        o.writeheader()
        o.writerows(rows)
    for gate in ("none", "rank", "continuous", "rounded, short pass", "rounded, two passes"):
        for eta in (1.2, 1.5):
            print(f"\ngate {gate}, loader efficiency {eta}")
            sub = sorted((r for r in rows if r["gate"] == gate and r["eta"] == eta), key=lambda r: r["score_M"])[:8]
            for r in sub:
                print(f"  brot {r['brot']} J {r['J']:2d}  ({r['R']:2d},{r['B']:3d},{r['C']:2d}) A {r['A']:4d} RC {r['RC']:4d} Q {r['Q']} T_heur {r['T_heur']} loader {r['loader_ccx']:6.0f}  score {r['score_M']:6.1f}M  cont {r['continuous']:5.2f}  rounded {r['rounded']:5.2f} / {r['rounded_long']:5.2f} mHa")

    # Frontier error against score at brot 7, J 5: smallest score for every error level.
    ib = BROT.index(7)
    err = np.sqrt(cont**2 + rounding(Rg * Bg) ** 2)
    Q = qubits(ib, 5)
    front = []
    for eta in (1.2, 1.5):
        S = LAM * Q * (T[ib] + 2 * eta * 15 * bound(A, 35)) / 1e6
        order = np.argsort(np.where(OK[ib], S, np.inf), axis=None)
        best = np.inf
        for i in order:
            e = err.flat[i]
            if e < best - 0.25:
                best = e
                front.append(dict(eta=eta, R=int(Rg.flat[i]), B=int(Bg.flat[i]), C=int(Cg.flat[i]), Q=int(Q.flat[i]), T_heur=int(T[ib].flat[i]), score_M=float(S.flat[i]), continuous=float(cont.flat[i]), rounded=float(e)))
            if best < 14:
                break
    with open(guard.WORK / "pareto_front_b7J5.csv", "w", newline="") as h:
        o = csv.DictWriter(h, front[0].keys())
        o.writeheader()
        o.writerows(front)
    print("\nerror / score frontier at brot 7, J 5 (model errors):")
    for r in front:
        if r["rounded"] < 30:
            print(f"  eta {r['eta']}  ({r['R']:2d},{r['B']:3d},{r['C']:2d})  Q {r['Q']} T_heur {r['T_heur']}  score {r['score_M']:6.1f}M  cont {r['continuous']:5.2f}  rounded {r['rounded']:5.2f}")


if __name__ == "__main__":
    main()
