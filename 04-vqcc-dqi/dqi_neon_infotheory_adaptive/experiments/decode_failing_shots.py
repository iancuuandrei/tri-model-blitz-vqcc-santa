"""Decode exact RS error weights k and failure causes for the 5 failing shots in qv2_baseline_6draws."""
import json
import sys
from pathlib import Path
import numpy as np

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
sys.path[:0] = [
    str(OUT / "kme_py"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]
import kickmix as km
from kickmix_engine import dqi as kme_dqi

F = km.GF2Field(12)

def bm(S):
    C = [1]; B = [1]; L = 0; m = 1; b = 1
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C) and C[i]:
                d ^= F.mul(C[i], S[n - i])
        if d == 0:
            m += 1
        else:
            T = list(C)
            coef = F.mul(d, F.invert(b))
            if len(C) < len(B) + m:
                C.extend([0] * (len(B) + m - len(C)))
            for i, bi in enumerate(B):
                if bi:
                    C[i + m] ^= F.mul(coef, bi)
            if 2 * L <= n:
                L = n + 1 - L; B = T; b = d; m = 1
            else:
                m += 1
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return L, C

def poly_eval(p, x):
    acc = 0
    for c in reversed(p):
        acc = F.mul(acc, x) ^ c
    return acc

def gf24_mul(a, b, delta=2048):
    a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
    aa, bb = F.mul(a0, b0), F.mul(a1, b1)
    return (aa ^ F.mul(delta, bb)) | ((F.mul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def poly_eval_gf24(p, x, delta=2048):
    acc = 0
    for c in reversed(p):
        acc = gf24_mul(acc, x, delta) ^ c
    return acc

KMB = OUT / "baseline/qv2_m4_baseline.kmb"
vpath = str(PROJ / "data/official/verifiers/dqi/verify_submission_dqi.py")
task = kme_dqi.DQITask(str(KMB), verifier_path=vpath)
task.circuit_hash = "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"
v, spec = task.v, task.spec
tables = v.FieldTables(F)
wp = v.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2

# Check failing shots from default salt (and also check dqi_draw_3 if we find its batch)
cases = [("", 49, 219), ("", 128, 237), ("", 279, 244)]
# Also import finish places & real_reference to test why they fail!
sys.path.insert(0, "/tmp/dqi_neon_m4/build/fixed_input/runs/20261118T033800Z-dqi-block-source")
from quadratic import M, places, deflate, add, scale, pad

results = []
for salt, bi, si in cases:
    tlist = task.tasks(salt=salt)
    rng = np.random.default_rng(tlist[bi][1])
    syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256, wp)
    S = [int(x) for x in syn[si]]
    L, C = bm(S)
    # Reversed locator D(x) = x^L C(1/x) (monic of degree L), or padded to degree 35!
    D = list(reversed(C)) + [0] * (36 - len(C))
    # Check D(1), D(0), and finish_map places[0..7]!
    d_at_1 = poly_eval(D, 1)
    d_at_0 = D[0]
    a_odd = [M.sqrt(x) for x in D[1::2]]
    a_ev = [M.sqrt(x) for x in D[::2]]
    lead_a = a_odd[-1]
    place_zeros = [i for i in range(8) if places[i].reduce(D) == (0, 0)]
    # Check deflate chain in finish_map!
    finish_why = None
    if not lead_a:
        finish_why = "a_odd[-1]==0 (D[35]==0)"
    elif place_zeros:
        finish_why = f"places_zero={place_zeros}"
    else:
        qt = M.div(a_ev[-1], lead_a)
        bb = add(a_ev, scale(a_odd, qt))
        aa = a_odd
        for i in range(8):
            m = places[i]
            df, why = deflate(aa, bb, m)
            if why:
                finish_why = f"deflate_stage_{i}:{why}"
                break
            _, _, aa, bb = df
        if finish_why is None and (not bb or not bb[0]):
            finish_why = "terminal_bb0==0"
    # Check extractor double nodes alpha_a = 2a + theta (a=0..16)
    # Wait: syndromes are S_j = sum e_k * alpha^{j*k}; C(x) = prod (1 + X_k x)
    # Check if C has roots in GF(2^12) -> count roots (should equal L)
    rec = dict(salt=salt or "<default>", batch=bi, shot=si, true_weight_L=L,
               D0=d_at_0, D1=d_at_1, D35=D[35], D34=D[34],
               finish_why=finish_why)
    print(json.dumps(rec), flush=True)
    results.append(rec)

(OUT / "experiments/failing_shots_diagnosis.json").write_text(json.dumps(results, indent=2) + "\n")
