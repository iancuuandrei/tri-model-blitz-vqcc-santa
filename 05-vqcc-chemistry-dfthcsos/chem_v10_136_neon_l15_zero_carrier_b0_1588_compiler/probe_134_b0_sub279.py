# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverable 3C: Probe #134 (A=1,473, 3,597 CCX/pass) B0 (279 CCX)
for sub-279 (278.5 or 278.0) via lower n_pref_lock (8, 9), prefix_start, rolling anchors,
and Multi-CCZ_IF terminal cleanup!
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

from guard136 import DIR_131, DIR_134, INP_129, WORK_DIR, peak_rss_bytes, safe_dump_json

os.environ["ASTRA_NATIVE"] = str(DIR_131 / "native100")
sys.path.insert(0, str(DIR_134 / "src"))

import cache89
import leader as l
from columns93 import dbits, ends, gd, pack
from verify136 import serialize_ops, verify_single_kmb


def main():
    t0 = time.monotonic()
    w129 = np.load(INP_129)["angle_words"].astype(np.uint8)
    B0 = w129[:, :5].copy()
    z0 = np.zeros_like(B0)
    G = [pack(col) for col in gd(w129[::8, :5]).T]

    # Get cached 96-write pairs via exact #134 leader.solve_m8_paired_planes!
    import json
    scheds = json.loads((DIR_134 / "src/schedules.json").read_text(encoding="utf-8"))
    row0 = scheds[0]
    from b0_131 import rolling_components
    masks = [int(v, 16) for v in row0["rolling_quadratics"]]

    x0, y0 = ends(w129, 0)
    pairs0 = l.solve_m8_paired_planes(dbits(x0 ^ y0), [], [18], 77, 1, 96, 6)
    print(f"Loaded exact #134 B0 pairs: len={len(pairs0[0])} in {time.monotonic()-t0:.2f}s", flush=True)

    best = (279.0, None)
    trials = []
    # Sweep n_pref_lock in (7, 8, 9), prefix_start in (68, 70, 71, 72, 74), anc in (5, 4)
    # Note: #134 B0 = 279 achieved 4 initial stalls [0,1,2,3] with (nl=10, ps=69, anc=5)!
    # Can nl=8 or nl=9 with higher prefix_start (71..74) reduce stalls from 4 -> 3 (278.0 CCX!!)?
    for n_lock in (8, 9, 7):
        for p_start in (70, 72, 74, 68):
            for anc in (5, 4):
                for seed in (294, 136):
                    def protect(step, free, early, live, pending, rs=54):
                        if step < rs:
                            return []
                        try:
                            return rolling_components(free, early, live, pending, masks)
                        except Exception:
                            return []
                    try:
                        ops, meta = cache89.compile_leader_38(
                            w129, 0, G,
                            sched_seed=seed, n_threads=1,
                            n_pref_lock=n_lock, n_keep_anc_override=anc,
                            prefix_start=p_start, budget=8_000_000,
                            pairs_cached=pairs0, verify=False,
                            pool=27, cut=18, protect_late=protect,
                        )
                        ccx = sum(o[0] == "CCX" for o in ops)
                        ccz = sum(o[0] == "CCZ" for o in ops)
                        exp_c = ccx + 0.5 * ccz
                        rec = dict(
                            n_lock=n_lock, p_start=p_start, anc=anc, seed=seed,
                            ccx=ccx, ccz=ccz, expected=exp_c,
                            stalls=len(meta.get("stalls", [])),
                            hi=meta.get("hi"), n_term=meta.get("n_term"),
                        )
                        trials.append(rec)
                        print(
                            f"  nl={n_lock:2d} ps={p_start} anc={anc} sd={seed:3d} -> exp={exp_c:5.1f} "
                            f"(hi={meta.get('hi')}, stalls={len(meta.get('stalls',[]))}, term={meta.get('n_term')})",
                            flush=True,
                        )
                        if exp_c < best[0]:
                            raw = serialize_ops(ops, j=5, ns=11)
                            v = verify_single_kmb(raw, z0, B0, mode="strict", salt="136-b0-sub279", repeats=16)
                            (WORK_DIR / f"champ134_B0_exp{exp_c:.1f}.kmb").write_bytes(raw)
                            best = (exp_c, dict(rec=rec, verify=v))
                            print(f"  >>> NEW #134 B0 RECORD: {exp_c:.1f} VERIFIED! obs={v['observed_mean_one_way']:.5f}", flush=True)
                    except Exception as exc:
                        trials.append(dict(n_lock=n_lock, p_start=p_start, anc=anc, seed=seed, error=str(exc)))
                        continue
            if time.monotonic() - t0 > 240:
                break
        if time.monotonic() - t0 > 240:
            break

    safe_dump_json(
        WORK_DIR / "probe_134_b0_results.json",
        dict(baseline_134_b0=279.0, best_found=best[0], best_detail=best[1], n_trials=len(trials), trials=trials, peak_rss_mb=round(peak_rss_bytes()/1e6, 2)),
    )
    print(f"DONE #134 B0 probe in {time.monotonic()-t0:.1f}s! best={best[0]:.1f} rss={peak_rss_bytes()/1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
