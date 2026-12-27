# SPDX-License-Identifier: Apache-2.0
"""M3 complete round trip (Q, T_eq, score) for the three ways to finish after M -> (s, r).
Pure ledger arithmetic; every input is either measured in this folder (m3a/m3b/x_audit JSON) or an
emitted Council #1 Round 3 number (quoted below).  PROJECTIONS, not circuits.

Row model, calibrated on emitted ledgers (round trip, Toffolis):
  front division by an (m+1)-bit odd divisor: rows = 23 - m, forward (m+1)/row, reverse x1.05, +12 repair
      check: m=7 -> 16*8*2.05+12 = 274.4   (emitted DIV1 265.5, DIV2 276.5)
             m=6 -> 17*7*2.05+12 = 256.0   (emitted 251.5, 263.5)
             m=4 -> 19*5*2.05+12 = 206.8   (emitted 202.75, 209.25)
  MAIN (26 digits, folded head): emitted 247.5 / 304.25 / 371.5 / 423.0 for m = 4..7 -> +58.5 per m
  ROOT + CENTRE: emitted 70 + 18 (m=7).  This folder's non-restoring recurrence gives the centred odd
      divisor directly: forward sum_{j=2..m+1} j, reverse the same with >= m+1 clean wires.
"""
import json
import v2lib as L

m3b = json.load(open(L.HERE / "m3b_results.json"))
xa = json.load(open(L.HERE / "x_audit_results.json"))
m3a2 = json.load(open(L.HERE / "m3a2_results.json"))
NORM, FOLD, END = 94.25, 21.0, 147.0


def div(m):
    return (23 - m) * (m + 1) * 2.05 + 12


def main(m):
    return 423.0 + 58.5 * (m - 7)


def root_nr(m):
    return 2 * sum(range(2, m + 2))


OUT = {}
# calibration: DD7 as emitted vs this model
dd7_emitted = NORM + 70 + 18 + 265.5 + 276.5 + FOLD + 198 + 423 + END
dd7_model = NORM + 88 + 2 * div(7) + FOLD + 198 + main(7) + END
OUT["calibration_DD7"] = dict(emitted_sum=dd7_emitted, model_sum=round(dd7_model, 1),
                              Q=36, rot=237.27, score_model=round(36 * (dd7_model + 237.27)))

rows = []
# A: three divisions at full root (m = 10: odd 11-bit s, 9 variable bits)
m = 10
isq = [c for c in m3b["configs"] if c["fwd_mode"] == "gidney" and c["rev_mode"] == "gidney"][0]["toffoli_round_trip"]
rot_A = 228.0          # optimistic: between the round (223.0) and odd (252.0) exact words of m3a2
for ho, lab in ((60, "HO 60 (optimistic)"), (120, "HO 120")):
    T = NORM + isq + 2 * div(m) + FOLD + ho + main(m) + END
    for F in (24, 26):
        Q = 3 + 9 + F + 2
        rows.append(dict(arch="A  three divisions at m=10 (= direct division with a full root)", detail=f"{lab}, field {F}",
                         Q=Q, toffoli=round(T, 1), rot=rot_A, score=round(Q * (T + rot_A))))
# B: streamed leading term (R -> 2R mod s, measured 2k-1 per tick each way) + divisions for the linear term
tick = [t for t in xa["M2"]["ticks"] if t["k"] == 11][0]["round_trip_per_output_bit"]
for ticks in (36, 37):
    lead = ticks * tick
    lin = 3 * div(m)                                    # r / s^3: three short divisions, quotient kept
    T = NORM + isq + lead + lin + 60 + END
    Q = 4 + 9 + 13 + 11 + 14 + 3                        # k, s, r, R, 14-bit X register, mask + carries
    rows.append(dict(arch="B  streamed 1/s (zero quotient wires) + divided linear term", detail=f"{ticks} ticks",
                     Q=Q, toffoli=round(T, 1), rot=rot_A + 7 * 14, score=round(Q * (T + rot_A + 7 * 14))))
# C: Chebyshev cubic in s_lo with 33 coefficient rows (0.10 tol units, m3a) into a 26-bit word
co = 26 + 21 + 16 + 11
T_C = NORM + isq + 2 * (3 * 31 + (5 * 21 + 5 * 16 + 5 * 11) * 2) + 3 * div(m) + 60 + END
rows.append(dict(arch="C  per-s_hi Chebyshev cubic for 1/s + divided linear term", detail=f"{co} coefficient bits per row",
                 Q=4 + 9 + 13 + 26 + 21 + 3, toffoli=round(T_C, 1), rot=rot_A, score=round((4 + 9 + 13 + 26 + 21 + 3) * (T_C + rot_A))))
OUT["M3_round_trips"] = rows
for r_ in rows:
    print(r_)
# stackable: root + centre in one recurrence on the existing chassis
OUT["stackable_root_centre"] = {f"m={m_}": dict(nonrestoring_round_trip=root_nr(m_), clean_wires=m_ + 1,
                                                emitted_ROOT_plus_CENTRE={7: 88.0, 6: 84.5, 4: 64.0}.get(m_))
                                for m_ in (4, 6, 7)}
print(OUT["calibration_DD7"])
print(OUT["stackable_root_centre"])
L.dump("m3c_results.json", OUT)
