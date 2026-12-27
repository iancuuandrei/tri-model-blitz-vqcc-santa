"""Pareto frontier of (R, B, C, brot, J) under the exact official cost model + the measured laws.

Laws used (see DOSSIER, each with its evidence class):
  capacity      e_c  = kappa / (R B^2)            kappa_screen = 2.15e6, kappa_best = 1.90e6  [mHa]   (measured)
  rank          R C >= 400                         (C is not the bottleneck above this; measured rank sweeps)
  quantisation  e_q(brot) = e_q7 * 2^(7-brot),     e_q7 = 13.5 mHa (public table), added in quadrature   (measured/scaling)
  acceptance    e_c^2 + e_q^2 <= 19.95^2
  loader        L_pub = 2.639 * A * brot/7  CCX/pass   (public 3,217 at A = 1,219, brot 7)
                L_cnt = K * t,  t^2 + (2 n + m) t = m A,  m = J brot, n = address bits, K = ceil(75/J)
                        (counting lower bound for an unstructured table; free XOR / Clifford)
score = lambda_eff * Q * (T_heur + 2 L),  lambda_eff = 46.9

Output: results/10_frontier.json and a printed table.
"""
import math

import fx_common as fx
import fx_cost as c

LAM = 46.9
KAPPA = {"screen": 2.15e6, "best": 1.90e6}
EQ7 = 13.5
LIMIT = 19.95


def counting_bound(A, brot, J):
    n = math.ceil(math.log2(A))
    m = J * brot
    k = math.ceil(75 / J)
    b = 2 * n + m
    t = (-b + math.sqrt(b * b + 4 * m * A)) / 2
    return k * t


def best_c(R, B, brot, rc_min=400):
    """Cheapest C with R*C >= rc_min (T_heur is not monotone in C because of QROAM block sizes)."""
    best = None
    for C in range(max(1, math.ceil(rc_min / R)), min(B, math.ceil(rc_min / R) + 6) + 1):
        h = c.heuristic(R, B, C, brot)
        if h is None:
            continue
        key = (h[0] * (h[1] + h[2]), C)
        if best is None or key < best[0]:
            best = (key, C, h)
    return best


def main():
    rows = []
    for brot in (6, 7, 8):
        eq = EQ7 * 2 ** (7 - brot)
        if eq >= LIMIT:
            rows.append({"brot": brot, "feasible": False, "reason": f"e_q = {eq:.1f} mHa alone exceeds {LIMIT} mHa"})
            continue
        ec_max = math.sqrt(LIMIT ** 2 - eq ** 2)
        for kname, kappa in KAPPA.items():
            terms_min = kappa / ec_max
            for B in list(range(40, 260)):
                R = math.ceil(terms_min / (B * B))
                if R < 1 or R > 200 or R * B < 300:
                    continue
                bc = best_c(R, B, brot)
                if bc is None:
                    continue
                _, C, h = bc
                A = fx.N + R * B
                for J in (5, 6, 7):
                    q = c.q_total(R, B, C, brot, J)
                    lp = 2.639 * A * brot / 7.0
                    lc = counting_bound(A, brot, J)
                    rows.append({
                        "brot": brot, "kappa": kname, "R": R, "B": B, "C": C, "J": J, "A": A, "RB2": R * B * B,
                        "e_c": kappa / (R * B * B), "e_q": eq, "T_heur": h[0], "Q": q,
                        "score_public_loader_M": LAM * q * (h[0] + 2 * lp) / 1e6,
                        "score_counting_bound_M": LAM * q * (h[0] + 2 * lc) / 1e6,
                        "score_zero_loader_M": LAM * q * h[0] / 1e6,
                        "ccx_per_pass_for_195M": c.ccx_budget(195e6, LAM, R, B, C, brot, J),
                        "ccx_per_pass_for_175M": c.ccx_budget(175e6, LAM, R, B, C, brot, J),
                        "ccx_per_address_for_195M": c.ccx_budget(195e6, LAM, R, B, C, brot, J) / A,
                        "ccx_per_address_for_175M": c.ccx_budget(175e6, LAM, R, B, C, brot, J) / A,
                        "L_public": lp, "L_counting": lc})
    feas = [r for r in rows if r.get("feasible", True)]
    out = {"assumptions": {"lambda_eff": LAM, "kappa": KAPPA, "e_q7_mHa": EQ7, "limit_mHa": LIMIT}, "rows_total": len(feas)}
    for brot in (7, 8):
        for kname in KAPPA:
            sub = [r for r in feas if r["brot"] == brot and r["kappa"] == kname]
            for key in ("score_public_loader_M", "score_counting_bound_M", "score_zero_loader_M"):
                top = sorted(sub, key=lambda r: r[key])[:8]
                out[f"brot{brot}_{kname}_{key}"] = top
                print(f"\n== brot {brot}, kappa {kname}, ranked by {key}")
                for r in top:
                    print(f"  ({r['R']:3d},{r['B']:3d},{r['C']:3d}) J{r['J']} A {r['A']:5d} e_c {r['e_c']:5.2f} T_h {r['T_heur']:5d} Q {r['Q']:3d} "
                          f"pub {r['score_public_loader_M']:6.1f}M  cnt {r['score_counting_bound_M']:6.1f}M  zero {r['score_zero_loader_M']:6.1f}M  "
                          f"need@195 {r['ccx_per_pass_for_195M']:6.0f} ({r['ccx_per_address_for_195M']:.2f}/addr)  need@175 {r['ccx_per_pass_for_175M']:6.0f} ({r['ccx_per_address_for_175M']:.2f}/addr)")
    out["brot6"] = [r for r in rows if r.get("brot") == 6][:1]
    # shared-frame (covering design) architecture: nominal (R,B,C), n distinct two-body rows
    shared = []
    for (R, B, C) in [(9, 127, 45), (13, 127, 32), (16, 127, 26), (22, 95, 19), (26, 79, 16), (31, 63, 13), (38, 63, 11), (48, 63, 9), (64, 63, 7)]:
        h = c.heuristic(R, B, C, 7)
        q = c.q_total(R, B, C, 7, 5)
        terms = R * B * B
        n_min = math.ceil(math.sqrt(terms))                       # THC limit: all covered pairs distinct
        for n in sorted({n_min, 436, 512 - fx.N, 572, 948, R * B}):
            if n < n_min or n > R * B:
                continue
            a_eff = fx.N + n
            lp = 2.639 * a_eff
            shared.append({"R": R, "B": B, "C": C, "terms_RB2": terms, "n_two_body_rows": n, "rows_total": a_eff,
                           "multiplicity": R * B / n, "T_heur": h[0], "Q": q,
                           "score_public_class_per_distinct_row_M": LAM * q * (h[0] + 2 * lp) / 1e6,
                           "ccx_per_pass_for_175M": c.ccx_budget(175e6, LAM, R, B, C, 7, 5),
                           "ccx_per_distinct_row_for_175M": c.ccx_budget(175e6, LAM, R, B, C, 7, 5) / a_eff})
    out["shared_frame_scenarios"] = shared
    print("\n== shared-frame scenarios (IF capacity ~ nominal R B^2 survives sharing and the loader cost follows distinct rows)")
    for s in shared:
        print(f"  nominal ({s['R']:3d},{s['B']:3d},{s['C']:3d}) n {s['n_two_body_rows']:5d} mult {s['multiplicity']:5.2f} T_h {s['T_heur']} Q {s['Q']}  "
              f"score@2.64/row {s['score_public_class_per_distinct_row_M']:6.1f}M   need@175: {s['ccx_per_pass_for_175M']:6.0f}/pass = {s['ccx_per_distinct_row_for_175M']:.2f}/row")
    fx.dump_json(fx.HERE / "results" / "10_frontier.json", out)


main()
