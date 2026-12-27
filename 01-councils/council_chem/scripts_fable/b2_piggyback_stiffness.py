"""Bridge #2 (physics half): what does Neon's zero-cost piggyback really cost in two-body error?

Mechanism (Neon 4.2): a bit plane of one Givens column may be ANY GF(2)-linear combination of the D live basis
wires, so it can be made exact on up to D chosen rows and is arbitrary on all other rows.  A word whose lowest p
planes are arbitrary is a (7-p)-bit word on a shifted grid: first-order distortion x 4^p.

Exact first-order ledger with the per-word stiffness  h[b,k] = a[b,k]^2 * 4||Z_b||_F^2  (no integrals):
    eps(schedule) = sum_k sum_{b not matched in column k} h[b,k] (4^{p_k} - 1) / sum h
Two ways of choosing the D matched rows of a plane:
    stiff : the D stiffest words of THAT column            (best possible for the mechanism)
    rowW  : the D rows of largest ||w||_2^2, same for all columns   (what Neon's script 06 does)

Calibration of  e_q -> e_q * sqrt(1 + eps)  against real coordinated searches (wave-12 dense water-filling, METHOD.md):
all 75 LSB planes locked for every row plus the second bit on 35 (39) columns gave 36.42 (29.67) mHa on the
13-group (15-group) fits.  The script predicts those numbers from the same stiffness ledger.

Output: results/b2_piggyback_stiffness.json.  RAM < 200 MB.
"""
import importlib
import math

import _paths
import fx_common as fx
import numpy as np

qt = importlib.import_module("05_quant_theory")


def stiffness(name):
    u, w, edges = qt.load_basin(name)
    R, B, C = w.shape
    uf = u.reshape(R * B, fx.N)
    theta = fx.angles_from_vectors(uf, edges)
    a, _ = qt.incoming_amplitudes(theta, edges)
    s2 = np.zeros(R * B)
    for r in range(R):
        x = np.einsum("bc,bp,bq->cpq", w[r], u[r], u[r], optimize=True)
        z = np.einsum("bc,cpq->bpq", w[r], x, optimize=True)
        s2[r * B:(r + 1) * B] = 4.0 * np.sum(z * z, axis=(1, 2))
    roww = np.sum(w.reshape(R * B, C) ** 2, axis=1)
    return a ** 2 * s2[:, None], roww, (R, B, C)


def schedule_eps(h, planes, D, mode, roww=None):
    """planes[k] = number of piggy-backed (arbitrary outside the matched rows) low planes of column k, in the
    order of DESCENDING column stiffness (column 0 = stiffest).  Fractional values are split between floor/ceil."""
    total = h.sum()
    order = np.argsort(-h.sum(axis=0))
    extra = 0.0
    if mode == "rowW":
        top_rows = np.argsort(-roww)[:D]
        matched_row = np.zeros(h.shape[0], dtype=bool)
        matched_row[top_rows] = True
    for rank, k in enumerate(order):
        p = planes[rank]
        if p <= 0:
            continue
        col = h[:, k]
        if mode == "stiff":
            unmatched = np.sort(col)[: max(col.size - D, 0)].sum()
        else:
            unmatched = col[~matched_row].sum()
        lo, frac = math.floor(p), p - math.floor(p)
        factor = (1 - frac) * (4.0 ** lo - 1) + frac * (4.0 ** (lo + 1) - 1)
        extra += unmatched * factor
    return float(extra / total)


def neon_planes(full_bits_per_batch, J):
    """Neon's r_full per batch (sum over the J words of the batch of 'full' bits) -> piggy-backed planes per column.
    brot = 7 with one sign-gauge plane: 6 informative planes per word, so p = 6 - full_bits_per_word."""
    planes = []
    for rf in full_bits_per_batch:
        words = min(J, 75 - len(planes))
        planes += [6.0 - rf / words] * words
    return planes


def main():
    out = {}
    scenarios = {
        "p=1 on all 75 columns (525 -> 450 planes)": [1.0] * 75,
        "p=2 on all columns": [2.0] * 75,
        "p=3 on all columns": [3.0] * 75,
        "Neon BP-A schedule, sum_r_full = 265 (J=6)": neon_planes([30, 24, 24, 24, 20, 20, 20, 20, 20, 18, 18, 18, 9], 6),
        "Neon BP-B schedule, sum_r_full = 242 (J=6)": neon_planes([30, 24, 24, 24, 18, 18, 18, 18, 15, 15, 15, 15, 8], 6),
    }
    for name, e_c, e_q in (("guarded_relaxed", 14.718, 13.54), ("w12_13x127x33", 10.480, 15.30)):
        h, roww, shape = stiffness(name)
        rows = h.shape[0]
        res = {"shape": list(shape), "rows": rows, "e_cont_mHa": e_c, "best_known_7bit_quant_part_mHa": e_q,
               "row_weight_concentration_top128": float(np.sort(roww)[::-1][:128].sum() / roww.sum()),
               "column_stiffness_share_of_top_D_words": {}}
        for D in (141, 160, 186, 283):
            share = np.mean([np.sort(h[:, k])[::-1][:D].sum() / h[:, k].sum() for k in range(h.shape[1])])
            res["column_stiffness_share_of_top_D_words"][str(D)] = float(share)
        table = []
        for label, planes in scenarios.items():
            for D in (141, 160, 186):
                for mode in ("stiff", "rowW"):
                    eps = schedule_eps(h, planes, D, mode, roww)
                    eq = e_q * math.sqrt(1 + eps)
                    table.append({"schedule": label, "full_planes": int(round(450 - sum(planes))), "D": D, "matched_rows_by": mode, "eps": eps,
                                  "e_q_predicted_mHa": eq, "e2_predicted_mHa": math.sqrt(e_c ** 2 + eq ** 2),
                                  "max_e_cont_for_20mHa": math.sqrt(max(19.95 ** 2 - eq ** 2, 0.0))})
        res["piggyback"] = table
        out[name] = res
        print(name, shape, "share of column stiffness in the top-D words:", {k: round(v, 4) for k, v in res["column_stiffness_share_of_top_D_words"].items()})
        for row in table:
            if row["D"] == 160:
                print(f"   {row['schedule']:48s} D=160 {row['matched_rows_by']:5s} eps {row['eps']:8.3f}  e_q {row['e_q_predicted_mHa']:7.2f}  e2 {row['e2_predicted_mHa']:7.2f}  needs e_c <= {row['max_e_cont_for_20mHa']:.2f}")
    # calibration of the multiplicative model on the 13-group cold basin (same shape as wave-12's dense water-filling)
    h, roww, shape = stiffness("w12_13x127x33")
    total = h.sum()
    col = h.sum(axis=0)
    order = np.argsort(col)                                     # least stiff first
    cal = []
    for label, n2, n3, measured in (("75 LSB + 35 second-bit columns (13x127x33, measured 36.42)", 35, 0, 36.423166),
                                    ("75 LSB + 39 second-bit columns (15x127x28 measured 29.67; our basin is 13x127x33)", 39, 0, 29.667763),
                                    ("75 LSB + 39 second + 12 third (15x127x28 measured 32.53)", 39, 12, 32.529935)):
        eps = 3.0 + (12.0 * col[order[:n2]].sum() + 48.0 * col[order[:n3]].sum()) / total
        eq = 15.30 * math.sqrt(1 + eps)
        cal.append({"config": label, "eps": float(eps), "e_q_predicted_mHa": eq,
                    "e2_predicted_mHa": math.sqrt(10.48 ** 2 + eq ** 2), "e2_measured_mHa": measured})
        print("calibration:", cal[-1])
    out["calibration_vs_wave12_waterfilling"] = cal
    fx.dump_json(_paths.RESULTS / "b2_piggyback_stiffness.json", out)


main()
