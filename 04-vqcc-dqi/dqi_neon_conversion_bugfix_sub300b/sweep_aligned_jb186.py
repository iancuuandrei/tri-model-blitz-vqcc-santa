# SPDX-License-Identifier: Apache-2.0
"""Exact 3-second dry-run measurement of ALIGNED nodes a=6..16 IN vs OUT of ALIGNED with early_jb186."""
import os, sys
from pathlib import Path
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
SRC = BUILD / "conf_build/dqi_source/src"
RUNS = BUILD / "fixed_input/runs"
sys.path[:0] = [
    str(ROOT),
    str(BUILD / "code"),
    str(SRC / "controller_work/after_v3/integration_v7"),
    str(RUNS / "20261119T020200Z-return-payments"),
    str(RUNS / "20261119T020000Z-dqi-peak"),
]
import source_cache
c = source_cache.activate(SRC)
os.chdir(SRC)
import v7_pipeline as V7
V7.configure()
c()
import confluent_ext as CE
import rank_one_endpoint as ROE
ROE.install()
import aligned_native as AN
import charts
charts.install(BUILD)

# Measure exact aligned.altered vs (J_A=183 + early_jb186=186) AND chart overhead for a=6..16!
pair_file = RUNS / "20261119T020200Z-return-payments/minorcircuit_22187.json"
import early_jb186

for a in range(6, 17):
    d = ROE.data()[a]
    fs = bool(d['fully_split'])
    # Count exact Toffolis in aligned._orig_update(a, False)
    b = km.CircuitBuilder()
    w1, w2, ca = [b.create_quantum_register(24, x) for x in ('w1', 'w2', 'ca')]
    ex = type('E', (), {'b': b, 'A': V7.P.Arithmetic})()
    AN.update(ex, w1, w2, ca, a, False)
    t_upd = int(b.finish_circuit().operation_statistics().num_toffoli_like)

    # Count exact Toffolis in aligned.altered for b_node=2..a-1 (both A and B!)
    t_al_pair = 0
    for bb in range(2, a):
        b = km.CircuitBuilder()
        hd, w1, ca, w2 = [b.create_quantum_register(24, x) for x in ('h', 'w1', 'ca', 'w2')]
        ex = type('E', (), {'b': b, 'A': V7.P.Arithmetic, 'RQ': CE.Ext(V7).RQ})()
        AN.altered(ex, hd, w1, ca, w2, bb, a, 'A', False)
        AN.altered(ex, hd, w1, ca, w2, bb, a, 'B', False)
        t_al_pair += int(b.finish_circuit().operation_statistics().num_toffoli_like)
    # Forward + Return for a in ALIGNED:
    # - With HOIST_NODES (all a>=2): initial=True is skipped!
    # - old_double(b=1) adds _orig_update(False) fwd + rev = 2 * t_upd
    # - exit adds update(False) fwd + rev = 2 * t_upd  (for a=16 fwd fused_conj_and_chart_154 saves -44!)
    # - Wait: does source_fusion_native affect a>=7? Check!
    t_in_aligned = 2 * t_al_pair + 4 * t_upd - (44 if a == 16 else 0)
    # OUT of ALIGNED with early_jb186 (J_A = 183, J_B = 186 -> 369 per (bb,a) per dir -> 738 per (bb,a)):
    t_out_aligned = (a - 2) * 2 * (183 + 186)
    diff = t_out_aligned - t_in_aligned
    print(f"a={a:2d} (fs={str(fs):5s}, b=2..{a-1:2d}, cnt={a-2:2d}): upd={t_upd:2d}  "
          f"al_pairs={2*t_al_pair:4d}  in_AL={t_in_aligned:4d}  out_AL(jb186)={t_out_aligned:4d}  "
          f"DROP_DELTA={diff:+5d} T")
