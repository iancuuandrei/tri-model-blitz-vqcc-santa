# SPDX-License-Identifier: Apache-2.0
"""Track 3 Deep Non-Adder HMR Audit of Astra #69 across HO (FIVE, LIFT, RECOVER),
DIV2 (j=12..18, DIV2_LOW), and MAIN (BM_HEAD frame16/15/14/w23, head.init, BM restore_top).

Measures exact forward/reverse Toffolis, free wires, HMR counts, and tests algebraic degree
and potential sub-1-Toffoli HMR / CCZ / phase-folding cuts on every non-adder block!
"""
import os, sys, json, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"


def load_astra69():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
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
    return zf


def eval_formula_tt(prog):
    """Return exact truth table and ANF degree/term count of a single-output formula dict."""
    n = len(prog["inputs"])
    gates = prog["gates"]
    N = 1 << n
    vals = np.zeros((n + len(gates), N), dtype=np.uint8)
    idx = np.arange(N, dtype=np.int64)
    for i in range(n):
        vals[i] = (idx >> i) & 1
    for gi, g in enumerate(gates):
        L = np.zeros(N, dtype=np.uint8)
        for v in g["left"]:
            L ^= 1 if v < 0 else vals[v]
        R = np.zeros(N, dtype=np.uint8)
        for v in g["right"]:
            R ^= 1 if v < 0 else vals[v]
        vals[n + gi] = L & R
    out = np.zeros(N, dtype=np.uint8)
    for v in prog["outputs"][0]:
        out ^= 1 if v < 0 else vals[v]
    # ANF via Mobius transform
    anf = out.copy()
    for b in range(n):
        step = 1 << b
        for s in range(0, N, 2 * step):
            anf[s + step : s + 2 * step] ^= anf[s : s + step]
    nz = np.flatnonzero(anf)
    degs = [bin(int(m)).count("1") for m in nz]
    return n, len(gates), max(degs) if degs else 0, len(nz), out, anf


def main():
    zf = load_astra69()
    import angles, build, core, formulae, sparse

    c, _ = build.make(angles.fit(), "root")

    # 1. Exact per-stage non-adder vs adder breakdown
    row_f = {}
    row_r = {}
    for tag, tgt, src, cin, fc_f, fc_r, tf, tr in c.rows:
        row_f[tag] = row_f.get(tag, 0.0) + tf
        row_r[tag] = row_r.get(tag, 0.0) + tr

    print("=== ASTRA #69 EXACT STAGE BREAKDOWN: ADDER ROWS vs NON-ADDER BLOCKS ===")
    summary = {}
    for i, item in enumerate(c.tags):
        pos, tag = item[0], item[1]
        end = c.tags[i + 1][0] if i + 1 < len(c.tags) else len(c.ops)
        ops = c.ops[pos:end]
        if tag == "END":
            tf = c.toffolis_exp(ops)
            print(f"  {tag:10s}: total={tf:7.3f} (endpoint, unmirrored)")
            summary[tag] = dict(total=tf, fwd=tf, rev=0.0, adders=0.0, non_adder=tf)
            continue
        tf = c.toffolis_exp(ops)
        tr = c.toffolis_exp(c.rev(ops))
        rf = row_f.get(tag, 0.0)
        rr = row_r.get(tag, 0.0)
        naf = tf - rf
        nar = tr - rr
        # Count op kinds in forward and reverse
        rev_ops = c.rev(ops)
        n_hmr_f = sum(1 for op in ops if op[0] in ("HMR", "AND_ERASE", "CAND_ERASE"))
        n_hmr_r = sum(1 for op in rev_ops if op[0] in ("HMR", "AND_ERASE", "CAND_ERASE"))
        n_ccz_f = sum(1 for op in ops if op[0] in ("CCZ", "CCCZ"))
        n_ccz_r = sum(1 for op in rev_ops if op[0] in ("CCZ", "CCCZ"))
        print(f"  {tag:10s}: total={tf+tr:7.3f} (F={tf:6.2f}, R={tr:6.3f}) | "
              f"adders={rf+rr:7.3f} (F={rf:6.2f}, R={rr:6.3f}) | "
              f"NON-ADDER={naf+nar:6.3f} (F={naf:6.2f}, R={nar:6.3f}) | HMR(F/R)={n_hmr_f:2d}/{n_hmr_r:2d}")
        summary[tag] = dict(total=tf + tr, fwd=tf, rev=tr, adders=rf + rr, non_adder=naf + nar,
                            non_adder_f=naf, non_adder_r=nar, hmr_f=n_hmr_f, hmr_r=n_hmr_r)

    # 2. Audit every formula in formulae.py!
    print("\n=== FORMULAE.PY EXACT ALGEBRAIC COMPLEXITY & WIRE/COST AUDIT ===")
    f_summary = {}
    for nm in ("frame16", "frame15", "frame14", "w22", "w23", "w24", "q18", "q19", "q20", "lift"):
        if not hasattr(formulae, nm):
            continue
        prog = getattr(formulae, nm)
        n, ng, deg, nterms, _, _ = eval_formula_tt(prog)
        print(f"  {nm:10s}: n_in={n}, n_AND={ng}, ANF_deg={deg}, ANF_terms={nterms:3d}, inputs={prog['inputs']}")
        f_summary[nm] = dict(n_in=n, n_and=ng, anf_deg=deg, anf_terms=nterms)

    # 3. Audit sparse.restore_top exact function (7 inputs -> 1 output, currently 6.5 T!)
    # Evaluate restore_top via K.Sim on all 128 inputs!
    from vendor import invsqrt_fc_kit as K
    t_rt = core.Tape(10)
    # 7 inputs on 0..6, output on 7, 2 free wires 8..9
    t_rt.free = [8, 9]
    sparse.restore_top(t_rt, list(range(7)), 7)
    rt_cost = t_rt.toffolis_exp(t_rt.ops)
    s = K.Sim(128, 10)
    idx = np.arange(128, dtype=np.int64)
    for i in range(7):
        s.q[i] = (idx >> i) & 1
    s.run(t_rt.ops)
    rt_tt = s.q[7].astype(np.uint8)
    rt_anf = rt_tt.copy()
    for b in range(7):
        step = 1 << b
        for st in range(0, 128, 2 * step):
            rt_anf[st + step : st + 2 * step] ^= rt_anf[st : st + step]
    rt_nz = np.flatnonzero(rt_anf)
    rt_degs = [bin(int(m)).count("1") for m in rt_nz]
    print(f"\n=== sparse.restore_top AUDIT ===")
    print(f"  cost={rt_cost:.3f} T (2 free wires), n_in=7, ANF_deg={max(rt_degs)}, ANF_terms={len(rt_nz)}")
    print(f"  degree histogram: { {d: rt_degs.count(d) for d in sorted(set(rt_degs))} }")

    # 4. Audit BM_HEAD frame16, frame15, frame14, w23 EXACT emitted costs & free wires in Astra #69!
    print("\n=== BM_HEAD & DIV2 EXACT FREE-WIRE COUNTS ===")
    # Inspect ops inside BM_HEAD by checking exact cost of each frame call
    import program as P
    for nm, n_free, init0 in [("frame16", 2, False), ("frame15", 2, False), ("frame14", 2, False),
                              ("w23", 2, False), ("w23", 1, False)]:
        prog = getattr(formulae, nm)
        n = len(prog["inputs"])
        tp = core.Tape(n + 1 + 3 + n_free)
        tp.free = list(range(n + 4, n + 4 + n_free))
        borrow = list(range(n + 1, n + 4))
        P.via(tp, list(range(n)), n, prog, borrow=borrow, initial_zero=init0)
        cf = tp.toffolis_exp(tp.ops)
        cr = tp.toffolis_exp(tp.mirror(tp.ops))
        print(f"  via({nm:8s}, free={n_free}, init0={init0}): fwd={cf:5.2f} T, mirror={cr:5.2f} T, sum={cf+cr:5.2f} T")

    # 5. Check exact DIV2 free wires at j=12..18 in Astra #69!
    print("\n=== DIV2 ROW-BY-ROW CHECK (rows 13..24) ===")
    for idx_r, r in enumerate(c.rows):
        if r[0] == "DIV2":
            print(f"  row {idx_r:2d}: len_tgt={len(r[1]):2d} (L={len(r[1])-2}), fc_f={r[4]}, fc_r={r[5]}, tf={r[6]:5.2f}, tr={r[7]:6.3f}")

    # 6. Check EXACT LIFT reverse_lift_and_release breakdown!
    pos_lift = [it[0] for it in c.tags if it[1] == "LIFT"][0]
    pos_next = [it[0] for it in c.tags if it[0] > pos_lift][0]
    lift_ops = c.ops[pos_lift:pos_next]
    lift_rev = c.rev(lift_ops)
    print(f"\n=== LIFT DETAILED GATE COUNTS ===")
    from collections import Counter
    print("  FWD:", Counter(op[0] for op in lift_ops), "T_exp=", c.toffolis_exp(lift_ops))
    print("  REV:", Counter(op[0] for op in lift_rev), "T_exp=", c.toffolis_exp(lift_rev))

    # 7. Check EXACT RECOVER detailed gate counts!
    pos_rec = [it[0] for it in c.tags if it[1] == "RECOVER"][0]
    pos_rec_next = [it[0] for it in c.tags if it[0] > pos_rec][0]
    rec_ops = c.ops[pos_rec:pos_rec_next]
    rec_rev = c.rev(rec_ops)
    print(f"\n=== RECOVER DETAILED GATE COUNTS ===")
    print("  FWD:", Counter(op[0] for op in rec_ops), "T_exp=", c.toffolis_exp(rec_ops))
    print("  REV:", Counter(op[0] for op in rec_rev), "T_exp=", c.toffolis_exp(rec_rev))

    out = dict(stages=summary, formulae=f_summary, restore_top=dict(cost=rt_cost, deg=max(rt_degs), terms=len(rt_nz)))
    with open(os.path.join(NEON_DIR, "exp7b_non_adder_audit.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved exp7b_non_adder_audit.json")


if __name__ == "__main__":
    main()
