# SPDX-License-Identifier: Apache-2.0
"""Round 2: audit of the certified Cut 9 chassis (61,604.69, Q 36) from its own source and receipts.
Read-only inputs: src_cr/vendor/imodel.py (reference recurrences) and src_cr/output/build.json
(the emitter's stage and row ledger).

D1  CENTRE.  The emitted ROOT + CENTRE is compared with the centred non-restoring recurrence of
    Round 1 (m3b), on all 3,133,452 inputs: same root, same remainder, same Toffoli count?
D2  Rows.  Is every forward row already at the two-clean-wire rolling price?  What is the exact
    reverse premium, by stage and by clean-wire count, and what would one wire more or less do?
D3  Ledger arithmetic: gaps to the V30 stage estimates, budgets for 58,584 / 56,000 / 54,000,
    Q 35 against Q 36 thresholds, M3 with a bipolar multiplier.
"""
import json
import sys
from pathlib import Path
import numpy as np
import v2lib as L

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr")
sys.path.insert(0, str(SRC / "vendor"))
import imodel as M          # noqa: E402  (pure NumPy reference model of the chassis)

OUT = {}

# ------------------------------------------------------------------ D1
ok_root = ok_delta = True
umax_centred = umax_uncentred = 0.0
for lo, x, k, n in L.chunks():
    kk, nn, q, delta = M.norm_root(x)
    assert (nn == n).all() and (kk == k).all()
    # Round 1 recurrence: digits +-1, S odd, R = (top 2j bits) - S^2, nine digits (leading 1 + 8)
    S = np.ones(len(x), dtype=np.int64)
    R = (n >> 20) - 1
    S8 = R8 = None
    for j in range(2, 10):
        pair = (n >> (22 - 2 * j)) & 3
        neg = R < 0
        R = np.where(neg, 4 * R + pair + (4 * S - 1), 4 * R + pair - (4 * S + 1))
        S = np.where(neg, 2 * S - 1, 2 * S + 1)
        if j == 8:
            S8, R8 = S.copy(), R.copy()
    ok_root &= bool((S == 2 * q + 1).all())                       # ninth digit is forced: S9 = 2q+1 = d
    ok_delta &= bool((16 * R + (n & 15) == delta).all())           # delta = n - 16 d^2, two's complement
    c = 8.0 * q + 4
    umax_centred = max(umax_centred, float((np.abs(delta) / (c * c)).max()))
    c8 = 8.0 * S8
    umax_uncentred = max(umax_uncentred, float((np.abs(n - 64 * S8 * S8) / (c8 * c8)).max()))
b = json.load(open(SRC / "output" / "build.json"))
stage = {s[0]: s for s in b["stages"]}
OUT["D1_centre"] = dict(
    ninth_digit_root_equals_2q_plus_1=ok_root, remainder_equals_delta=ok_delta,
    emitted_ROOT=stage["ROOT"][3:], emitted_CENTRE=stage["CENTRE"][3:],
    closed_form_8_digits=sum(range(2, 9)), closed_form_row_9=9, closed_form_9_digits=sum(range(2, 10)),
    net_toffoli_delta=sum(range(2, 10)) - (stage["ROOT"][3] + stage["CENTRE"][3]),
    max_abs_u_with_centre=umax_centred, max_abs_u_without_centre=umax_uncentred,
    note="CENTRE is row 9 of the same recurrence; dropping it is the m = 6 chassis, not a saving")
print("D1", OUT["D1_centre"], flush=True)

# ------------------------------------------------------------------ D2
rows = []
for r in b["rows"]:
    st, tg, src, cin, cf, cr, f, v = r[:8]
    a = len(tg) - 2 + (cin is not None)          # ANDs of a ripple row with constant ends
    rows.append(dict(stage=st, w=len(tg), cin=cin is not None, Cf=cf, Cr=cr, fwd=f, rev=v, ands=a))
fwd_min = sum(1 for r in rows if r["fwd"] <= r["ands"])
by_stage = {}
for r in rows:
    s = by_stage.setdefault(r["stage"], dict(rows=0, fwd=0.0, rev=0.0, premium=0.0))
    s["rows"] += 1; s["fwd"] += r["fwd"]; s["rev"] += r["rev"]; s["premium"] += r["rev"] - r["fwd"]
prem_by_c = {}
for r in rows:
    key = f"Cr={r['Cr']}"
    prem_by_c[key] = round(prem_by_c.get(key, 0.0) + r["rev"] - r["fwd"], 2)
premium_total = sum(s["premium"] for s in by_stage.values())
# measured reverse price of the regular 8-AND row on C clean wires (METHOD.md; Astra's game table agrees for C >= 3)
GAME8 = {2: 12.25, 3: 10.25, 4: 9.5, 5: 9.0, 6: 8.5, 7: 8.0}
bm = [r for r in rows if r["stage"] == "BM"]
plus_one = sum(GAME8[min(7, r["Cr"] + 1)] - r["rev"] for r in bm)
to_seven = sum(GAME8[7] - r["rev"] for r in bm)
minus_one_rev = sum(GAME8[max(2, r["Cr"] - 1)] - r["rev"] for r in bm if r["Cr"] > 2)
OUT["D2_rows"] = dict(
    rows=len(rows), rows_already_at_or_below_ripple_minimum_forward=fwd_min,
    forward_clean_wires_min=min(r["Cf"] for r in rows), by_stage=by_stage,
    reverse_premium_total=premium_total, reverse_premium_by_clean_wires=prem_by_c,
    BM_rows=dict(count=len(bm), one_more_reverse_wire=plus_one, seven_reverse_wires=to_seven,
                 one_fewer_reverse_wire=minus_one_rev,
                 one_fewer_forward_wire_lower_bound=len(bm) * 2.0),
    non_row_overhead={s[0]: [s[3] - by_stage.get(s[0], dict(fwd=0))["fwd"], s[4] - by_stage.get(s[0], dict(rev=0))["rev"]]
                      for s in b["stages"] if s[0] in by_stage})
print("D2", json.dumps(OUT["D2_rows"], indent=1)[:1800], flush=True)

# ------------------------------------------------------------------ D3
cut9 = dict(NORM=97.0, ROOT=70.0, CENTRE=18.0, DIV1=332.5, FOLD_K=14.0, DIV2=244.5, HO=46 + 49.5 + 13 + 17.75 + 8.5,
            MAIN=39 + 44.75 + 112 + 152 + 37 + 43.75, END=143.0, AFFINE=-6.0)
v30 = dict(NORM=46 + 37.78125, ROOT=70.0, CENTRE=18.0, DIV1=332.5, FOLD_K=0.0, DIV2=241.0, HO=120.0,
           MAIN=185 + 212.375, END=126.0, AFFINE=0.0)
assert abs(sum(cut9.values()) - 1476.25) < 1e-9
LANE1_T, LANE1_ROT = 1471.75, 61442.59 / 36 - 1471.75
gap = {k_: round(cut9[k_] - v30[k_], 3) for k_ in cut9}
budgets = {}
for tgt in (58583.97, 56500, 56000, 54000):
    budgets[str(tgt)] = {f"Q={Q}": {f"rot={rot}": round(tgt / Q - rot - LANE1_T, 1) for rot in (round(LANE1_ROT, 2), 223.0, 219.0, 196.5)}
                         for Q in (35, 36)}
wire = (LANE1_T + LANE1_ROT) / 35
# Q 35 candidates (emitted Round 3 of Council #1) against Lane 1
q35 = {}
for name, T, rot, ho in (("DD6 (Neon emitted)", 1578.25, 235.53, 365.0), ("CR6 (Neon emitted, LOW estimated)", 1612.75, 223.79, 323.5)):
    q35[name] = dict(score=round(35 * (T + rot), 1), HO_block=ho,
                     HO_needed_to_tie_lane1=round(ho - (35 * (T + rot) - 61442.59) / 35, 1),
                     HO_needed_for_58584=round(ho - (35 * (T + rot) - 58583.97) / 35, 1),
                     HO_needed_for_56500=round(ho - (35 * (T + rot) - 56500) / 35, 1))
# M3 with Neon's bipolar multiplier: the only multiplier is r x c1(s) (13 x 14); everything else is unchanged
m3_mac = dict(isqrt=130, lead_division=26 * 11 * 2.3, c1_lookup=510 + 64, mac_round_trip=2 * 13 * 13, quad=60, norm_end=97 + 157)
m3_mac["toffoli"] = round(sum(m3_mac.values()), 1)
m3_mac["Q_shared_word"] = 3 + 9 + 13 + 14 + 27 + 2
m3_mac["score"] = round(m3_mac["Q_shared_word"] * (m3_mac["toffoli"] + 228))
OUT["D3_ledger"] = dict(cut9=cut9, v30_estimate=v30, gap=gap, gap_total=round(sum(gap.values()), 3),
                        lane1=dict(T=LANE1_T, rot=round(LANE1_ROT, 3), score=61442.59, one_wire_worth=round(wire, 2)),
                        extra_toffoli_allowed_vs_lane1=budgets, q35=q35, m3_with_bipolar_mac=m3_mac,
                        q37_gain_from_reverse_wire=round(plus_one, 2),
                        q37_score_if_only_BM_gains=round(37 * (LANE1_T + LANE1_ROT + plus_one), 1))
print("D3", json.dumps(OUT["D3_ledger"], indent=1), flush=True)
L.dump("r2_chassis_audit.json", OUT)
