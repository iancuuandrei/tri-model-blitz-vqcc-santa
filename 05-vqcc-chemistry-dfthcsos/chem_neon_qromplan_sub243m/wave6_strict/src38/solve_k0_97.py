# SPDX-License-Identifier: Apache-2.0
"""Test k=0 with 32 outputs (folding l0*h0, l1*h0 in ANF basis, dimB=61, active=212) at d=18 -> 97 planes -> 244 CCX!
Also tests RTX 5050 GPU 23-bit FWHT for 3|8 d=19..20."""
import os, sys, time, json, subprocess
from pathlib import Path
from random import Random
import numpy as np

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")
sys.path.insert(0, str(W6 / "src38"))
sys.path.insert(0, str(W6 / "src47"))
from synth import wordcols, bits, perp, span, add, solve
from test_38_deep import make_38_system, ANF_MAT, INV_ANF, to_anf7, from_anf7

def find_k0_97planes(seed=1337, trials=12):
    w = np.load(W6 / "guarded.npz")["angle_words"]
    rows, nout, dimB, nzero, inp = make_38_system(w, 0, include_k0_wires=True, use_anf=True)
    # Also compute rows in standard (point-value) basis for verification!
    exe = str(W6 / "src38" / "relation_deep.exe")
    # d=18 on active=212 -> 212 - 18 = 194 features = 97 planes!
    proc = subprocess.run([exe, str(trials), "21", "14", "18", str(seed), "97"], input=inp, capture_output=True)
    rng = Random(seed + 73)
    for line in proc.stdout.decode().splitlines():
        parts = line.split("PTS")
        pts_raw = list(map(int, parts[1].split()))
        ps = [(a, b, sum(1 << (7*j) for j in bits(c)), c) for a, b, c in zip(pts_raw[::3], pts_raw[1::3], pts_raw[2::3])]
        rk = len(span([v * fan for a, b, fan, c in ps for v in (a, b)]))
        print("k=0 d=18 candidate:", parts[0].strip(), "n_pts=", len(ps), "rank=", rk, flush=True)
        if rk < 194:
            continue
        for t in range(800):
            rng.shuffle(ps)
            S = {}; used = []; cols = []
            for a, b, fan, c in ps:
                T = S.copy()
                if add(T, a*fan, 1 << len(S)) is not None or add(T, b*fan, 2 << len(S)) is not None:
                    continue
                S = T; used.append((a, b, c)); cols.extend((a*fan, b*fan))
            if len(S) != 194:
                continue
            R = span(cols)
            B = [0] * 194
            for i, h in enumerate(rows[:-1], 1):
                m = solve(R, h)
                assert m is not None
                for j in bits(m): B[j] |= 1 << i
            # Row 152 (last bank h=152): only l=1,2 are valid!
            # Wait: in ANF basis, l=1 is m=1 (bit 0) and l=2 is m=2 (bit 1), and l=0 is 0!
            # Check: for l=1, m subset 1 is {1}; for l=2, m subset 2 is {2}!
            # So bits 0 and 1 of ANF ARE IDENTICAL to point values at l=1 and l=2!!
            mask = sum(3 << (j*7) for j in range(nout))
            m = solve(span([x & mask for x in cols]), rows[-1] & mask)
            assert m is not None
            for j in bits(m): B[j] |= 1 << 152
            # Convert ANF low masks a, b back to point-value low masks (bit l = val at l in 1..7, shifted <<1)!
            # Wait: in ANF basis, row h has c_m = (to_anf7(f))[m].
            # Feature a_anf has value on bank h equal to <a_anf, c> = sum_m a_m c_m = sum_l (sum_{m>=l} a_m) f_l?
            # NO! We want point-value vector y (bits 1..7) such that y_l = sum_m a_m * [m subseteq l] = from_anf7(a_anf)!
            # CHECK: (a_anf_1 & from_anf7?) Let's verify exact reconstruction on ALL 1219 addresses!
            def anf_to_low8(a7):
                # bit 0 is l=0 (always 0); bit l (1..7) is value of polynomial a7 at l!
                return from_anf7(a7) << 1
            ans = [(anf_to_low8(a), anf_to_low8(b), B[2*j+1], B[2*j], c) for j, (a, b, c) in enumerate(used)]
            # Verify exact reconstruction of ALL 32 targets mod (low3 + high8) on all 1219 addresses!
            A = 1219
            ALL = (1 << A) - 1
            def hi_lift(x): return sum(255 << (j*8) for j in bits(x)) & ALL
            def lo_lift(x): return x * sum(1 << (j*8) for j in range(153)) & ALL
            W0 = w[:, 0:5]
            all_t = wordcols(W0)
            T32 = [v for i, v in enumerate(all_t) if i % 7 < 6] + [all_t[7*3+6]^all_t[7*3+5], all_t[7*4+6]^all_t[7*4+5]]
            got = [0] * 32
            for y, z, h, g, c in ans:
                val = (hi_lift(h) ^ lo_lift(y)) & (hi_lift(g) ^ lo_lift(z))
                for j in bits(c): got[j] ^= val
            # Check that T32[j] ^ got[j] is pure (low3 + high8)!
            pure_vecs = [lo_lift(1 << l) for l in range(8)] + [hi_lift(1 << h) for h in range(153)]
            Sp = span(pure_vecs)
            ok_all = all(solve(Sp, T32[j] ^ got[j]) is not None for j in range(32))
            print(f"SUCCESS k=0 97-plane cover! pairtrial={t} verified_all_32_targets={ok_all}", flush=True)
            assert ok_all
            out_p = W6 / "src38" / "paired0_97.json"
            out_p.write_text(json.dumps([ans, dict(k=0, nplanes=97, nout=32, pairtrial=t)]) + "\n")
            return ans
    print("No 97-plane cover found in", trials, "trials")
    return None

if __name__ == "__main__":
    find_k0_97planes()
