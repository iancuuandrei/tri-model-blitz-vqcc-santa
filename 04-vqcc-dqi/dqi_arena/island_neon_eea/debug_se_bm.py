"""Pinpoint exact gate/round where w=1_p3 diverges in SE-BM!"""
import sys
import numpy as np
import kickmix as km
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi")
import verify_submission_dqi as official_v
import dqi_se_bm_compiler as mod_bm

# Run with debug_print=False on w=1_p3 and w=2_a while checking S and B with max_drops=0 vs max_drops=2!
deg, ell = 4, 3
gf = km.GF2Field(deg)
m, n = 15, 6
tables = official_v.FieldTables(gf)

for md in [0, 1, 2]:
    circ, meta = mod_bm.compile_dqi_se_bm(deg=deg, mod=gf.modulus, ell=ell, m_code=m, max_drops=md, w_min=0)
    cases = [("w=0", {}), ("w=1_p0", {0: 1}), ("w=1_p3", {3: 5}), ("w=2_a", {1: 3, 7: 9}), ("w=3_a", {0: 1, 4: 7, 11: 13})]
    rng = np.random.default_rng(42)
    syns = np.zeros((len(cases), n), dtype=np.int64)
    mbuc = rng.integers(1, 16, size=(len(cases), m), dtype=np.int64)
    phases = np.zeros(len(cases), dtype=bool)
    for sh, (nm, err) in enumerate(cases):
        for i in range(n):
            acc = 0
            for p, v in err.items():
                acc ^= int(tables.antilog[(int(tables.log[v]) + (i + 1) * p) % m])
            syns[sh, i] = acc
        phases[sh] = (sum(int(v & int(mbuc[sh, p])).bit_count() for p, v in err.items()) & 1) == 1
    sim = km.Simulator(batch_size=len(cases), seed=7)
    sim.use_same_registers_as(circ)
    s_q, e_b, anc_q = official_v.validate_registers(circ, official_v.ProblemSpecDQI.benchmark_instance(m=m, n=n, degree=deg, num_shots=len(cases)))
    s_arr = km.array(s_q)
    in_s = official_v.to_bits(syns, deg)
    sim.write_across_shots(s_arr, in_s)
    sim.write_across_shots(km.array(e_b), official_v.to_bits(mbuc, deg))
    sim.do(circ)
    flips = sim.read_phase_flipped_across_shots()
    out_s = sim.read_across_shots(s_arr)
    out_a = sim.read_across_shots(anc_q)
    print(f"\n=== max_drops={md} (Q={meta['Q_peak']}) ===", flush=True)
    for sh, (nm, err) in enumerate(cases):
        s_ok = bool(np.array_equal(out_s[:, sh], in_s[:, sh]))
        a_ok = not bool(out_a[:, sh].any())
        p_ok = bool(flips[sh] == phases[sh])
        got_s = [sum(int(out_s[i * deg + bit, sh]) << bit for bit in range(deg)) for i in range(n)]
        print(f"  {nm:8s}: s_ok={s_ok} anc_ok={a_ok} ph_ok={p_ok} expS={list(syns[sh])} gotS={got_s}", flush=True)
