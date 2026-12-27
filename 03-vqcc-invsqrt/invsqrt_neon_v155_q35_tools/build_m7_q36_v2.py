#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Full Q=36 m=7 Hybrid invsqrt Circuit Builder (V2)!
Assembles:
  Stages 1-5: NORM_q34 + ROOT + CENTRE + DIV1_CR + DIV2_CR (div12_cr_q36.py + FCPOL + C1UNDO!)
  Stage 6:    H1_CR_Q36_V2 (h1_cr_q36_v2.py, 0 held c0!)
  Stage 7:    24-wire MAIN V2 (main_m7_q36_v2.py: HMR+ESOP framing, y[6] retire, C1ADD/C1UNDO!)
  Stage 8:    2-clean-wire residue-grouped 33-rotation END V2 (end_m7_q36_v2.py, native 4w F!)
  Mirror:     K.Circ.mirror_blocks(fwd_ops, c.blocks)

Usage: python build_m7_q36_v2.py [out_prefix]
"""
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["C1ADD"] = "1"
os.environ["C1UNDO"] = "1"
os.environ["C1CCZ"] = "1"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from main_m7_q36_v2 import apply_c1_patches, st_main_m7_q36_v2, load_main_progs_v2
from div12_cr_q36 import build_to_p19
from h1_cr_q36_v2 import st_h1_cr_q36_v2
from end_m7_q36_v2 import st_end_m7_q36_v2, load_end_progs_v2
from end_m7_q36 import default_angles_u64


def build_full_m7_q36_v2(out_kmx=None, cap=36, angles_u64=None, verify_ksim=True):
    t0 = time.time()
    apply_c1_patches()
    c, X, v, F, P19 = build_to_p19(cap=cap)
    c.tag("H1_CR_V2")
    U = st_h1_cr_q36_v2(c, P19, v, F)
    c.tag("MAIN_V2")
    FIELD = st_main_m7_q36_v2(c, U, v, F, progs=load_main_progs_v2())

    fwd_ops = list(c.ops)
    fwd_tof = c.toffolis_exp(fwd_ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    undo_tof = c.toffolis_exp(mir_ops)

    c.tag("END_V2")
    end_start = len(c.ops)
    st_end_m7_q36_v2(c, FIELD, v, F, angles_u64=angles_u64 or default_angles_u64(), progs=load_end_progs_v2())
    end_tof = c.toffolis_exp(c.ops[end_start:])

    c.tag("UNDO")
    c.ops.extend(mir_ops)

    tot_tof = c.toffolis_exp(c.ops)
    print(f"Built m7_q36_v2 in {time.time()-t0:.2f}s: peak={c.peak} next={c.next} ops={len(c.ops)}", flush=True)
    print(f"  stage_peaks={c.stage_peaks}", flush=True)
    print(f"  stage_counts_fwd={c.stage_counts()}", flush=True)
    print(f"  exp_Toffolis: fwd={fwd_tof:.1f} + end={end_tof:.1f} + undo={undo_tof:.1f} = TOTAL {tot_tof:.1f} (V1 was 2723.5!)", flush=True)
    assert c.peak <= cap and c.next <= cap

    if verify_ksim:
        import invsqrt_fc_gen as G
        xs = np.unique(np.concatenate([
            np.arange(1, 257, dtype=np.int64),
            np.linspace(257, 3133452, 512, dtype=np.int64),
        ]))
        tgt, tol = G.target_tol(xs)
        for seed in (7, 42):
            sim = K.Sim(len(xs), c.next + 2, seed=seed)
            sim.set_word(X, xs)
            sim.run(c.ops)
            ok_x = np.array_equal(sim.get_word(X), xs)
            others = [w for w in range(c.next) if w not in X]
            ok_a = not sim.q[others].any() if others else True
            tot_ang = sim.ang + np.where(sim.sign, np.uint64(1 << 63), np.uint64(0))
            err = (tot_ang - tgt).view(np.int64).astype(np.float64)
            ratio = float((np.abs(err) / tol).max())
            print(f"  K.Sim seed={seed} ({len(xs)} inputs): ok_x={ok_x} ok_a={ok_a} max_err/tol={ratio:.6f}", flush=True)
            assert ok_x and ok_a

    if out_kmx is not None:
        txt = K.kmx_text(c, X)
        Path(out_kmx).write_text(txt, encoding="ascii")
        print(f"  Wrote {out_kmx} ({len(txt)} bytes)", flush=True)
    return c, X


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else "m7_q36_v2"
    out_kmx = WORK / f"{prefix}.kmx"
    build_full_m7_q36_v2(out_kmx=out_kmx, cap=36, verify_ksim=True)
