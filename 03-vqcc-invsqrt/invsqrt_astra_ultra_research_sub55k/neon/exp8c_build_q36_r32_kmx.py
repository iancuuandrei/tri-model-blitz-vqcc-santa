# SPDX-License-Identifier: Apache-2.0
"""Track 1 Step 8C: Build & K.Sim-verify the COMPLETE 36-qubit, R=32 arbitrary-rotation
Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding invsqrt oracle (L=3, K=2, H-8h2),
write temporary _tmp_invsqrt_r32.kmx for official WSL kickmix + vqk all-3,133,452 verification
(caller deletes temporary .kmx/.kmb right after vqk verification!).
"""
import os, sys, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"
MASK64 = (1 << 64) - 1


def load_astra69():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.machinery.Loader if hasattr(importlib.machinery, "Loader") else importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vendor":
                spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                spec.submodule_search_locations = ["<zip:vendor>"]
                return spec
            rel = fullname.replace(".", "/") + ".py"
            if rel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            vrel = "vendor/" + rel
            if vrel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if module.__name__ == "vendor":
                return
            rel = module.__name__.replace(".", "/") + ".py"
            if rel not in names:
                rel = "vendor/" + rel
            src = zf.read(rel).decode("utf-8")
            module.__file__ = ASTRA69_ZIP + "/" + rel
            exec(compile(src, module.__file__, "exec"), module.__dict__)

    sys.meta_path.insert(0, ZipLoader())


def main():
    t0 = time.time()
    load_astra69()
    import router, build, angles, core
    from vendor import invsqrt_fc_kit as K
    import exp8b_emit_real_gate_folded_router as E8B

    # Monkeypatch router.route in memory (ZERO edits to Astra #69!)
    router.route = E8B.route_L3_folded
    coeff = angles.fit()
    c, data = build.make(coeff, "root")

    # Quick K.Sim sanity check on 2,048 inputs (x=1..512 + stratified across 3,133,452)!
    xs = np.concatenate([
        np.arange(1, 513, dtype=np.int64),
        np.linspace(513, 3133452, 1536, dtype=np.int64),
    ])
    s = K.Sim(len(xs), 36, seed=42)
    s.set_word(range(22), xs)
    start_q = s.q.copy()
    s.run(c.ops)
    assert np.array_equal(start_q, s.q), "FULL 36-QUBIT RESTORATION FAILED!"
    assert int(np.sum(s.q[22:])) == 0, "SCRATCH NOT ZERO!"

    # Check phase against exact 1/sqrt(x) target & tol!
    import math
    num = 1 << 130
    target = np.array([((math.isqrt(num // int(x)) + 1) >> 1) & MASK64 for x in xs], dtype=np.uint64)
    tol = np.array([math.isqrt(num // int(x)) >> 25 for x in xs], dtype=np.uint64)
    phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
    # Remove constant global phase offset (diff at x=1 -> actually compute median/best constant offset!)
    # Check if constant offset = coeff['bias'] (or exact global diff on x=1..2048):
    err_raw = (phi - target).view(np.int64)
    # Align arbitrary global phase using exact minimax feasible interval [max(rel-tol), min(rel+tol)]!
    diff0 = (phi - target) & np.uint64(MASK64)
    # Anchor at largest x (smallest tolerance, ~3e8!) so all residuals cluster tightly around 0!
    rel = (diff0 - diff0[-1]).view(np.int64)
    tol_i = tol.astype(np.int64)
    lo = int(np.max(rel - tol_i))
    hi = int(np.min(rel + tol_i))
    c_shift = (lo + hi) // 2
    err_c = np.abs(rel - c_shift)
    n_fail_sample = int(np.sum(err_c > tol_i))
    print(f"Full 36-qubit K.Sim check (N={len(xs)}): x_restored=True, scratch_clean=True, sample_fails={n_fail_sample}, "
          f"max_rel_ratio={float(np.max(err_c / tol_i.astype(np.float64))):.5f}x, min_slack={(hi - lo)//2:,}")
    if n_fail_sample > 0:
        bad = np.flatnonzero(err_c > tol_i)[:10]
        for bi in bad:
            print(f"  FAIL x={int(xs[bi])}: rel-c={int(rel[bi]-c_shift):,}, tol={int(tol_i[bi]):,}")
    assert n_fail_sample == 0, f"Sample phase check failed: {n_fail_sample}"

    # Emit KMX text and simplify via Astra #69's simplify()
    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a = build.simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    # Count exact Z_POW gates in KMX!
    zp_lines = [l for l in lines if l.startswith("Z_POW ")]
    kmx_path = os.path.join(NEON_DIR, "_tmp_invsqrt_r32.kmx")
    with open(kmx_path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote temporary {kmx_path} ({len(lines)} lines, {len(zp_lines)} Z_POW ops, "
          f"Q={c.peak}, est_T={data['estimate']:.3f}) in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
