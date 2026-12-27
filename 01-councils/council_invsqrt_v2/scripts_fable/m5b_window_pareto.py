# SPDX-License-Identifier: Apache-2.0
"""M5(b): cycle- and gate-accurate price of block-windowed carry-free phase accumulation for
phase = 2^k [ v/C - r c1(v) + HO ],  using the exact geometry measured by m5a (widths of v, r,
c1int, and of every window accumulator on all 3,133,452 inputs).

Gate model (Toffolis as the verifier counts them; a temporary AND is 1 to compute, 0 to measure away):
  slice add   controlled add of an L-bit slice of r at offset o into an a-bit accumulator:
              L mask ANDs + (a - o - 1) carry ANDs
  reverse     same count (the ANDs must be recomputed), x1.69 when only 2 clean wires are left
              (in-place MAJ/UMA, the 110/65 ratio measured in m3b)
  table       N-entry lookup: N - 2 ANDs; measured un-lookup: N/8 + 8
  bit of c1   one Boolean function of v into one wire: 16 ANDs (optimistic bound for 7-8 inputs)
  shift       barrel shift of an L-bit register by k in 0..10 into L+10 wires: 4 L + 11 CSWAPs
Three ways to supply c1(v):  REG  = hold all c1 positions in a register (one lookup),
                             BIT  = one wire, recompute each bit for every slice add,
                             CH4  = 4-bit chunks, one lookup per chunk per window per direction.
The 2^k factor is applied by shifting r (and v) once; rotations then sit at absolute weights.
"""
import json
import math
import v2lib as L

A = json.load(open(L.HERE / "m5a_results.json"))
NORM = 94.25                 # measured chassis price, round trip
HO = 150.0                   # quadratic + cubic + anchor table: optimistic placeholder
GUARD_LSB = 10               # product bits below 2^-43 turn are dropped (23 rows x 2^-43 = 0.07 tol)
OUT = {"rows": []}


def lin_cost(R, nb, w, a):
    """forward Toffolis and the number of slice adds for all (row, window) pairs above the guard."""
    tof, pairs, nwin = 0, 0, 0
    top = R + nb
    for b in range(0, -(-top // w)):
        if w * b + w <= GUARD_LSB:
            continue
        nwin += 1
        for j in range(nb):
            lo, hi = max(w * b, j), min(w * b + w, j + R)
            if hi > lo:
                tof += (hi - lo) + (a - (lo - w * b) - 1)
                pairs += 1
    return tof, pairs, nwin


for Mb in (64, 96, 128):
    d = A[f"Mb={Mb}"]
    R0, vb, nb, Nv = d["r_twos_complement_bits"], d["v_bits"], d["c1int_bits"], d["v_values"]
    margin = max(v_["margin"] for v_ in d["exact_uint64_single_word"].values())
    for w in (4, 5, 6, 8):
        a = w + d["window_accumulators_linear_product"][f"w={w}"]["carry_bits_max"]
        R = R0 + 10                                   # r pre-shifted by k
        f_lin, pairs, nwin = lin_cost(R, nb, w, a)
        # leading term v << k enters the top windows as one more row (no extra rotation wires)
        f_lead = (vb + 10) + 2 * a
        n_rot = nwin * a - 3                          # top three weights are Clifford + T
        crot = L.c_rot(n_rot, margin)
        shift = 2 * ((4 * R0 + 11) + (4 * vb + 11))   # r and v, there and back
        bij_lo = 2 * (35 + (Nv - 2) + 21 + (Nv // 8 + 8))               # needs a 22-wire table register
        bij_hi = 2 * (35 + 4 * ((Nv - 2) + (Nv // 8 + 8)) + 21)         # 6-bit chunks of T(v)
        for sup, wires_c, t_sup in (("REG", nb, (Nv - 2) + (Nv // 8 + 8)),
                                    ("BIT", 1, 2 * pairs * 16),
                                    ("CH4", 4, 2 * nwin * -(-nb // 4) * ((Nv - 2) + (Nv // 8 + 8)))):
            Q = 4 + vb + R + wires_c + a + 3          # k, v, shifted r, c1 supply, accumulator, mask + 2 carries
            for lab, rev, bij in (("optimistic", 1.0, bij_lo), ("two-clean-wire", 110 / 65, bij_hi)):
                tof = NORM + bij + shift + (f_lin + f_lead) * (1 + rev) + t_sup + HO
                OUT["rows"].append(dict(Mb=Mb, w=w, c1_supply=sup, model=lab, Q=Q, n_rot=n_rot,
                                        c_rot=round(crot, 1), toffoli=round(tof, 1),
                                        linear_fwd=f_lin, slice_adds=pairs, windows=nwin, acc_bits=a,
                                        bijection=bij, shift=shift, supply=t_sup,
                                        score=round(Q * (tof + crot))))

rows = OUT["rows"]
best = sorted(rows, key=lambda r_: r_["score"])
pareto = [r_ for r_ in best if not any(o["Q"] <= r_["Q"] and o["toffoli"] + o["c_rot"] <= r_["toffoli"] + r_["c_rot"]
                                       and o is not r_ and (o["Q"], o["toffoli"] + o["c_rot"]) != (r_["Q"], r_["toffoli"] + r_["c_rot"])
                                       for o in rows)]
OUT["pareto"] = pareto
OUT["best_optimistic"] = [r_ for r_ in best if r_["model"] == "optimistic"][:6]
OUT["best_two_clean_wire"] = [r_ for r_ in best if r_["model"] != "optimistic"][:6]
# what a carried 40-bit product register would cost instead (same arithmetic, one accumulator)
ref = []
for Mb in (64, 96, 128):
    d = A[f"Mb={Mb}"]
    R0, vb, nb, Nv = d["r_twos_complement_bits"], d["v_bits"], d["c1int_bits"], d["v_values"]
    f = nb * (R0 + (R0 + 1))                          # nb controlled adds of an R0-bit number
    ref.append(dict(Mb=Mb, Q=4 + vb + R0 + nb + (R0 + nb) + 3, toffoli_linear_fwd=f,
                    note="plain shift-add multiplier into a full product register"))
OUT["reference_full_register_multiplier"] = ref
print(f"{'Mb':>4} {'w':>2} {'c1':>4} {'model':>15} {'Q':>3} {'rot':>4} {'C_rot':>6} {'Tof':>8} {'score':>8}")
for r_ in sorted(rows, key=lambda r_: (r_["model"], r_["score"]))[:14] + [r_ for r_ in best if r_["model"] != "optimistic"][:8]:
    print(f"{r_['Mb']:>4} {r_['w']:>2} {r_['c1_supply']:>4} {r_['model']:>15} {r_['Q']:>3} {r_['n_rot']:>4} "
          f"{r_['c_rot']:>6} {r_['toffoli']:>8} {r_['score']:>8}")
print("pareto:", [(r_["Mb"], r_["w"], r_["c1_supply"], r_["model"], r_["Q"], r_["toffoli"], r_["c_rot"], r_["score"]) for r_ in pareto])

# Idealised floor: grant M5 a free 2^k factor (no shift, no extra wires), free c1 bits (one wire),
# free carries (only the partial-product ANDs above the guard, forward and back), the cheap
# bijection, and the 17-significant-bit float coefficient.  Nothing below this is buildable.
floor = []
for Mb in (64, 96, 128):
    d = A[f"Mb={Mb}"]
    R0, vb, Nv = d["r_twos_complement_bits"], d["v_bits"], d["v_values"]
    margin = max(v_["margin"] for v_ in d["exact_uint64_single_word"].values())
    pp = sum(1 for i in range(R0) for j in range(17) if i + j >= 6)       # float c1: 17 rows, guard 6 bits
    for w in (4, 5, 6, 8):
        a = w + 5
        nwin = -(-33 // w)                                                # 33 weights 2^-4 .. 2^-36 (k shifts in)
        n_rot = nwin * a - 3
        crot = L.c_rot(n_rot, margin)
        Q = 4 + vb + R0 + 1 + a + 3
        tof = NORM + 2 * (35 + (Nv - 2) + 21 + (Nv // 8 + 8)) + 2 * pp + HO
        floor.append(dict(Mb=Mb, w=w, Q=Q, n_rot=n_rot, c_rot=round(crot, 1), toffoli_floor=round(tof, 1),
                          partial_products=pp, score_floor=round(Q * (tof + crot))))
OUT["idealised_floor"] = floor
print("idealised floor (free 2^k, free c1 bits, free carries):")
for f_ in sorted(floor, key=lambda f_: f_["score_floor"])[:12]:
    print("  ", f_)
print("breakdown of the best buildable rows:")
for r_ in OUT["best_optimistic"][:2] + OUT["best_two_clean_wire"][:2] + [x_ for x_ in best if x_["c1_supply"] == "BIT"][:2]:
    print("  ", r_)
L.dump("m5b_results.json", OUT)
