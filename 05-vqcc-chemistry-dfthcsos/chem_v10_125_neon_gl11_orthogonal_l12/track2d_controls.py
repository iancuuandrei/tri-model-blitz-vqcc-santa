# SPDX-License-Identifier: Apache-2.0
"""Track 2D (#125): Honest Matched-Seed Controls on 1501 & GL(11,2) Test on A=1,219 via #121 stream.leader."""
from __future__ import annotations

import gc
import json
import sys
import time
import types

import numpy as np

from guard125 import (
    DIR_103,
    DIR_108,
    DIR_112,
    DIR_121,
    KICKMIX_DIR,
    VERIFIER_DIR,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
)
from gl11_ops import apply_affine_vec, synthesize_affine_ops
from track2_compiler_gl11 import (
    compile_rotated_loader_dynamic38,
    ends_words,
    load_real_words,
    verify_kmb_official_64shot,
)


def run_1501_identity_controls() -> list[dict]:
    """Matched-seed M=I controls on 1501 B4, B5, B14 using the EXACT same seeds (112, 129, 146) & speed=1.5."""
    w1501 = load_real_words("1501")
    I11 = np.eye(11, dtype=np.uint8)
    out = []
    for k, base_ccx, rot_ccx in [(4, 299, 295), (5, 299, 296), (14, 297, 293)]:
        x, y = ends_words(w1501, k)
        trials = []
        best = None
        for tr in range(3):
            raw, meta = compile_rotated_loader_dynamic38(x, y, I11, 0, seed=112 + 17 * tr, speed=1.5)
            ccx = sum(meta["components"].values())
            trials.append(dict(trial=tr, seed=112 + 17 * tr, ccx=ccx, two_ands=meta["two_ands"]))
            if best is None or ccx < best[0]:
                best = (ccx, raw, meta)
        rec = dict(
            A=1501,
            k=k,
            published_122_ccx=base_ccx,
            gl11_rotated_ccx=rot_ccx,
            matched_seed_identity_best_ccx=best[0],
            true_gl11_delta_vs_matched_seed=rot_ccx - best[0],
            trials=trials,
        )
        out.append(rec)
        print(
            f"[2D 1501-CTRL] B{k}: pub={base_ccx} id_3seed={best[0]} rot_3seed={rot_ccx} "
            f"(net_gl11={rot_ccx - best[0]:+d})",
            flush=True,
        )
        gc.collect()
    return out


def run_1219_gl11_test() -> list[dict]:
    """Test GL(11,2) 3+8 shear vs M=I on A=1,219 B0 (256), B1 (256), B11 (254) using #121 stream.leader."""
    # Set up clean guard shim before importing #121 stream.py
    if "guard" not in sys.modules:
        gmod = types.ModuleType("guard")
        gmod.ROOT = DIR_121
        gmod.peak = peak_rss_bytes
        gmod.peak_commit = peak_rss_bytes
        sys.modules["guard"] = gmod
    else:
        sys.modules["guard"].ROOT = DIR_121
    for p in (DIR_121, DIR_112, DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    import kmb_codec as codec
    import stream as s121

    w1219 = load_real_words("1219")
    rng = np.random.default_rng(12519)
    out_dir = WORK_DIR / "kmb_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []

    for k, base_ccx, base_seed in [(0, 256, 184), (1, 256, 185), (11, 254, 195)]:
        x, y = ends_words(w1219, k)
        delta_orig = x ^ y
        # 1) Matched-seed identity control
        id_trials = []
        id_best = 9999
        for tr in range(3):
            try:
                e, meta = s121.leader(delta_orig, seed=base_seed + 17 * tr, speed=1.5)
                ccx = sum(e.stats.values())
                id_trials.append(dict(trial=tr, ccx=ccx, stats=dict(e.stats)))
                id_best = min(id_best, ccx)
            except Exception as exc:
                id_trials.append(dict(trial=tr, error=repr(exc)))
        # 2) GL(11,2) 3+8 shears preserving bank 152 (rows 0..2) -> exact bijection of [0..1218]!
        rot_trials = []
        rot_best = None
        for tr in range(3):
            M = np.eye(11, dtype=np.uint8)
            if tr % 2 == 1:
                M[[0, 1]] = M[[1, 0]]
            C3 = rng.integers(0, 2, size=(3, 8), dtype=np.uint8)
            M[:3, 3:] = C3
            h_last = np.array([(152 >> b) & 1 for b in range(8)], dtype=np.uint8)
            c_low_vec = (C3 @ h_last) & 1
            c_int = sum(int(c_low_vec[b]) << b for b in range(3))
            ap = apply_affine_vec(M, c_int, np.arange(1219, dtype=np.int64))
            assert int(ap.max()) == 1218 and len(np.unique(ap)) == 1219
            delta_rot = np.zeros_like(delta_orig)
            delta_rot[ap] = delta_orig
            try:
                e, meta = s121.leader(delta_rot, seed=base_seed + 17 * tr, speed=1.5)
                ccx = sum(e.stats.values())
                rot_trials.append(dict(trial=tr, ccx=ccx, stats=dict(e.stats)))
                if rot_best is None or ccx < rot_best[0]:
                    cx_ops = synthesize_affine_ops(M, c_int)
                    raw = codec.encode_kmb(cx_ops + e.ops + list(reversed(cx_ops)))
                    rot_best = (ccx, raw, meta | dict(stats=dict(e.stats), bracket_cx_x=len(cx_ops)))
            except Exception as exc:
                rot_trials.append(dict(trial=tr, error=repr(exc)))
        v = None
        kmb_name = None
        if rot_best is not None:
            ccx, raw, meta = rot_best
            v = verify_kmb_official_64shot(raw, x, y, salt=f"125-1219-B{k}", strict=True)
            kmb_p = out_dir / f"rot_1219_B{k}_ccx{ccx}.kmb"
            kmb_p.write_bytes(raw)
            kmb_name = kmb_p.name
        rec = dict(
            A=1219,
            k=k,
            published_121_ccx=base_ccx,
            matched_seed_identity_best_ccx=id_best,
            gl11_rotated_best_ccx=(rot_best[0] if rot_best else None),
            delta_vs_published=((rot_best[0] - base_ccx) if rot_best else None),
            delta_vs_matched_seed=((rot_best[0] - id_best) if rot_best else None),
            id_trials=id_trials,
            rot_trials=rot_trials,
            kmb=kmb_name,
            verify=v,
        )
        out.append(rec)
        print(
            f"[2D 1219] B{k}: pub={base_ccx} id_3seed={id_best} rot_3seed={rec['gl11_rotated_best_ccx']} "
            f"(vs_pub={rec['delta_vs_published']}, vs_id={rec['delta_vs_matched_seed']}) 64-shot={bool(v)}",
            flush=True,
        )
        gc.collect()
    return out


def main():
    t0 = time.perf_counter()
    res1501 = run_1501_identity_controls()
    res1219 = run_1219_gl11_test()
    safe_dump_json(
        WORK_DIR / "track2d_controls.json",
        dict(
            elapsed_s=round(time.perf_counter() - t0, 2),
            peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
            controls_1501=res1501,
            tests_1219=res1219,
        ),
    )
    print(f"Track 2D complete in {time.perf_counter()-t0:.1f}s, peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
