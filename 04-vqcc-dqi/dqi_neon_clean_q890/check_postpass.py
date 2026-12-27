# SPDX-License-Identifier: Apache-2.0
"""Check post-pass savings on base_dqi.kmx + exact direct_cross vs update_residues math."""
import sys, time
from pathlib import Path

TMP = Path("/tmp/neon_q890_run")
QV2_TOOLS = TMP / "clean_src/qv2_overlay/tools/dqi_pair_v12"
sys.path.insert(0, str(QV2_TOOLS))

kmx = str(TMP / "base_dqi.kmx")
import retain, andmerge, rankmerge

t0 = time.time()
regq = retain.read_registers(kmx)
occ, idle, nlines = retain.scan(kmx, regq)
print(f"retain.scan ({time.time()-t0:.1f}s): lines={nlines}, regq={len(regq)}, dup_products={sum(1 for l in occ.values() if len(l)>1)}", flush=True)
repl, post, rstats = retain.plan(occ, idle, 60000, n_lines=nlines, extra=[], max_hops=8)
print(f"retain.plan(max_hops=8): {rstats}", flush=True)
kmx_ret = str(TMP / "base_ret.kmx")
retain.rewrite(kmx, kmx_ret, repl, post)
del occ, idle, repl, post

t1 = time.time()
chosen, astats = andmerge.plan(kmx_ret)
kmx_mf = str(TMP / "base_mf.kmx")
merged = andmerge.apply(kmx_ret, chosen, kmx_mf)
print(f"andmerge ({time.time()-t1:.1f}s): removed={merged}, {astats}", flush=True)

t2 = time.time()
edits, kstats = rankmerge.plan(kmx_mf)
kmx_rk = str(TMP / "base_rk.kmx")
rk = rankmerge.apply(kmx_mf, edits, kmx_rk)
print(f"rankmerge ({time.time()-t2:.1f}s): removed={rk}, {kstats}", flush=True)
