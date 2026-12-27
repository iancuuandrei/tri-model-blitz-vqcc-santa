"""Bridge #2: exact SpinFreeData_V1 scores of quotient frames x per-word don't-cares x J in {5..10}.

Pieces
  cost      : official SpinFreeData_V1 (imported from the verifier) for the NOMINAL (R,B,C), brot = 7
  rows      : distinct rows the loader sees (id bits = ceil(log2 rows)), from b1_quotient_search.json
  planes    : 7-bit words, one sign-gauge plane per column -> 6 informative planes per column (450 in all).
              A column may piggy-back its p lowest planes (Neon 4.2): exact on the D stiffest rows, arbitrary
              elsewhere.  The schedule {p_k} is chosen OPTIMALLY for a distortion budget eps by greedy marginal
              cost on the measured per-word stiffness of the public basin (fraction D/rows preserved).
  loaders   : (N) Neon's calibrated 4+x model  c_k = 11 + max(0, H - hb - n_inv) + (8|5) + ceil(5.47 H r_k / 75)
              (A) Astra's J=8 triangular compiler  c = 10 D_A - 67 + sum P_k,  P_k from Astra's own counting
                  obstruction  P >= 31 (H_b - 1) r_k / (2 (31 + H_b - 1) + 48)
              (C) counting bound  t^2 + (2 n + m) t = rows * r_k  per loader
  physics   : e2 = sqrt(e_c^2 + e_q^2 (1 + eps)); the row lists which (e_c) would still pass with e_q = 13.5 mHa.

Output: results/b2_scores.json.  RAM < 200 MB.
"""
import importlib
import json
import math

import _paths
import fx_common as fx
import fx_cost
import numpy as np

qt = importlib.import_module("05_quant_theory")
EQ7 = 13.5
LIMIT = 19.95


def public_stiffness():
    u, w, edges = qt.load_basin("guarded_relaxed")
    R, B, C = w.shape
    uf = u.reshape(R * B, fx.N)
    theta = fx.angles_from_vectors(uf, edges)
    a, _ = qt.incoming_amplitudes(theta, edges)
    s2 = np.zeros(R * B)
    for r in range(R):
        x = np.einsum("bc,bp,bq->cpq", w[r], u[r], u[r], optimize=True)
        z = np.einsum("bc,cpq->bpq", w[r], x, optimize=True)
        s2[r * B:(r + 1) * B] = 4.0 * np.sum(z * z, axis=(1, 2))
    return a ** 2 * s2[:, None]


def optimal_schedule(h, frac_matched, eps_max):
    """Greedy: repeatedly piggy-back one more plane of the column where it adds the least distortion.
    Returns planes p_k for columns in DESCENDING stiffness order, and the eps actually spent."""
    rows = h.shape[0]
    d = max(1, int(round(frac_matched * rows)))
    order = np.argsort(-h.sum(axis=0))
    unmatched = np.array([np.sort(h[:, k])[: rows - d].sum() for k in order]) / h.sum()
    p = np.zeros(75, dtype=int)
    eps = 0.0
    while True:
        cost = np.where(p < 6, unmatched * (4.0 ** (p + 1) - 4.0 ** p), np.inf)
        k = int(np.argmin(cost))
        if not np.isfinite(cost[k]) or eps + cost[k] > eps_max:
            break
        eps += cost[k]
        p[k] += 1
    return p, float(eps)


def batches(planes, J):
    """Full (non piggy-backed) informative planes per loader; columns are batched in descending stiffness."""
    full = 6 - np.asarray(planes)
    return [int(full[i:i + J].sum()) for i in range(0, 75, J)]


def neon_ccx(rows, r_batches, J):
    idb = max(1, math.ceil(math.log2(rows)))
    hb = idb - 4
    H = math.ceil(rows / 16) - 1
    tot = 0
    for k, r in enumerate(r_batches):
        free_h = hb + (0 if k == 0 else J)
        tot += 11 + max(0, H - free_h) + (8 if k == 0 else 5) + math.ceil(r * 5.47 * H / 75.0)
    return tot, H


def astra_ccx(rows, r_batches):
    hbanks = math.ceil(rows / 32)
    d_a = 26 + hbanks - 1 - math.ceil(math.log2(hbanks))
    base = len(r_batches) * d_a - 67 if len(r_batches) == 10 else None
    p = [math.ceil(31 * (hbanks - 1) * r / (2 * (31 + hbanks - 1) + 48)) for r in r_batches]
    return (base + sum(p)) if base is not None else None, d_a, sum(p)


def counting_ccx(rows, r_batches, J):
    n = max(1, math.ceil(math.log2(rows)))
    m = J * 7
    tot = 0.0
    for r in r_batches:
        b = 2 * n + m
        tot += (-b + math.sqrt(b * b + 4.0 * rows * r)) / 2.0
    return tot


def main():
    h = public_stiffness()
    b1 = json.loads((_paths.RESULTS / "b1_quotient_search.json").read_text())["designs"]

    def design(R, B, dim, budget):
        for d in b1:
            if (d["R"], d["B"], d["dim"], d["row_budget"]) == (R, B, dim, budget):
                return d
        return None

    cases = [("public (9,127,45), unshared", 9, 127, 45, 1219, 145161, 0, None)]
    for (R, B, dim, budget) in [(10, 127, 1, 1024), (13, 127, 1, 1024), (23, 127, 2, 1024), (31, 127, 2, 1024), (47, 127, 3, 1024),
                                (27, 111, 2, 1024), (31, 127, 3, 512), (47, 127, 4, 512), (63, 127, 4, 512), (55, 111, 4, 512)]:
        d = design(R, B, dim, budget)
        if d is None:
            continue
        cases.append((f"Q{'10' if budget == 1024 else '9'}: nominal ({R},{B},{d['C']}) x {dim} mask(s)", R, B, d["C"], d["rows_total"],
                      d["terms"], d["forced"], d["masks"]))
    out = {"assumptions": {"brot": 7, "e_q7_mHa": EQ7, "limit_mHa": LIMIT,
                           "matched_rows_per_plane": "D = 1 + 15 + H + 80 (Neon's live span with 80 MSB products)"}, "rows": []}
    for name, R, B, C, rows, terms, forced, masks in cases:
        idb = math.ceil(math.log2(rows))
        H = math.ceil(rows / 16) - 1
        two_body_rows = rows - fx.N
        d_span = 1 + 15 + H + 80
        frac = min(1.0, d_span / two_body_rows)
        for eps_max in (0.0, 0.10, 0.35, 0.60, 1.00):
            p, eps = optimal_schedule(h, frac, eps_max)
            ec_max = math.sqrt(max(LIMIT ** 2 - EQ7 ** 2 * (1 + eps), 0.0))
            for J in (5, 6, 7, 8, 9, 10):
                heur = fx_cost.heuristic(R, B, C, 7)
                q = fx_cost.q_total(R, B, C, 7, J)
                w_cap = 128 - idb - 7 * J
                if w_cap < H + 8 - 6:                        # full cache needs about H + 8 workspace qubits
                    continue
                rb = batches(p, J)
                cn, _ = neon_ccx(rows, rb, J)
                ca, d_a, psum = astra_ccx(rows, rb) if J == 8 else (None, None, None)
                cc = counting_ccx(rows, rb, J)
                row = {"design": name, "nominal": [R, B, C], "masks": masks, "rows": rows, "id_bits": idb, "H_banks": H,
                       "distinct_terms": terms, "forced_slots": forced, "J": J, "K": math.ceil(75 / J), "T_heur": heur[0], "Q": q,
                       "W_cap": w_cap, "eps_budget": eps_max, "eps_spent": eps, "matched_fraction_per_plane": frac,
                       "full_planes": int(sum(rb)), "piggybacked_planes": int(450 - sum(rb)),
                       "max_e_cont_for_pass_mHa": ec_max,
                       "ccx_neon_calibrated": cn, "ccx_counting_bound": cc, "ccx_astra_J8": ca}
                for lam in (46.862097, 47.0, 47.5):
                    row[f"score_neon_M@{lam:.3f}"] = lam * q * (heur[0] + 2 * cn) / 1e6
                    row[f"score_counting_M@{lam:.3f}"] = lam * q * (heur[0] + 2 * cc) / 1e6
                    if ca is not None:
                        row[f"score_astra_M@{lam:.3f}"] = lam * q * (heur[0] + 2 * ca) / 1e6
                out["rows"].append(row)
    fx.dump_json(_paths.RESULTS / "b2_scores.json", out)
    # compact print: best J per (design, eps) under the Neon-calibrated loader at lambda = 47.0
    print(f"{'design':46s} rows eps_sp full  J   Q   T_h   ccxN  scoreN  ccxC  scoreC | e_c must be <=")
    seen = {}
    for r in out["rows"]:
        key = (r["design"], r["eps_budget"])
        if key not in seen or r["score_neon_M@47.000"] < seen[key]["score_neon_M@47.000"]:
            seen[key] = r
    for (name, eps), r in seen.items():
        print(f"{name:46s} {r['rows']:4d} {r['eps_spent']:5.2f} {r['full_planes']:4d} {r['J']:2d} {r['Q']:4d} {r['T_heur']:5d} "
              f"{r['ccx_neon_calibrated']:5d} {r['score_neon_M@47.000']:7.1f} {r['ccx_counting_bound']:5.0f} {r['score_counting_M@47.000']:7.1f} | {r['max_e_cont_for_pass_mHa']:.1f}")


main()
