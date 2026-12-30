# SPDX-License-Identifier: Apache-2.0
"""Clean partial-bank L=12 exact fixup for margin_fit1 (A=1501, rem16=13 -> enforce quartets
[0,1,8,9] and [2,3,10,11] on partial bank h=93 so verify_structure confirms exact L=12!)."""
from __future__ import annotations

import time
import numpy as np

from guard140 import INP_123_MARGIN, WORK_DIR, peak_rss_bytes, safe_dump_json
from chem_feasibility_140 import (
    Chemistry,
    compute_exact_gh_cpu,
    eval_exact_lowmem,
    full_cpu_refit,
    project_coset_dp_suite,
    reorder_commuting_tree,
    verify_structure,
)


def main():
    t0 = time.monotonic()
    chem = Chemistry()
    with np.load(INP_123_MARGIN, allow_pickle=False) as z:
        q0 = z["angle_words"].astype(np.uint8)
        edges0 = z["tree_edges"].astype(np.int64)
        w0 = z["W"].astype(np.float64)
        o0 = z["H2_I"].astype(np.float64) - w0.sum(1)
    m0 = eval_exact_lowmem(q0, edges0, w0, o0, brot=7)
    g0, h0 = compute_exact_gh_cpu(q0, edges0, w0, o0)
    q0, edges0, g0, h0 = reorder_commuting_tree(q0, edges0, g0, h0)

    out = {}
    for batches in ([14], [12, 14]):
        bkey = "+".join(f"B{k}" for k in batches)
        out[bkey] = {}
        prot = np.zeros(75, dtype=bool)
        for kb in batches:
            prot[5 * (kb - 1) : 5 * (kb + 1)] = True
        for sc_name, m_t in (("Coset_L12_m20", 20), ("Coset_L12_m16", 16)):
            ts = time.monotonic()
            q_proj, w_proj = project_coset_dp_suite(q0, w0, g0, h0, batches, m_t, 12, allow_perm=True)
            st = verify_structure(q_proj, batches)
            assert all(v["L"] == 12 and v["m"] == m_t for v in st.values()), f"Expected exact L=12 m={m_t}, got {st}"
            m_raw = eval_exact_lowmem(q_proj, edges0, w_proj, o0, brot=7)
            q_ref, w_ref, o_ref, m_ref = full_cpu_refit(
                q_proj, edges0, w_proj, o0, prot, chem, lam_limit=max(46.97, m0["lambda_eff"] + 0.03)
            )
            st2 = verify_structure(q_ref, batches)
            assert st == st2
            rec = dict(
                scheme=sc_name,
                batches=batches,
                structure=st2,
                raw_before_refit=m_raw,
                after_refit=m_ref,
                delta_e1_mHa=round(m_ref["e1_mHa"] - m0["e1_mHa"], 4),
                delta_e2_mHa=round(m_ref["e2_mHa"] - m0["e2_mHa"], 4),
                delta_lam_eff=round(m_ref["lambda_eff"] - m0["lambda_eff"], 6),
                seconds=round(time.monotonic() - ts, 2),
                peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
            )
            out[bkey][sc_name] = rec
            print(
                f"[EXACT L=12 PATCH] {bkey:8s} {sc_name:14s} | {st2} | raw={m_raw['e1_mHa']:.2f}/{m_raw['e2_mHa']:.2f} -> "
                f"REFIT e1={m_ref['e1_mHa']:.3f}({rec['delta_e1_mHa']:+.3f}) e2={m_ref['e2_mHa']:.3f}({rec['delta_e2_mHa']:+.3f}) "
                f"lam={m_ref['lambda_eff']:.5f} [{rec['seconds']}s {rec['peak_rss_mb']}MB]",
                flush=True,
            )
    safe_dump_json(WORK_DIR / "patch_coset_l12_margin.json", out)
    print(f"DONE Exact L=12 patch in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
