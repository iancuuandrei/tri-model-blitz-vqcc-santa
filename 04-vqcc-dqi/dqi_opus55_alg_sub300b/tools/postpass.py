# SPDX-License-Identifier: Apache-2.0
"""QV2 post-passes on an already emitted full.kmb (the exact sequence of the kit's build_np.py, minus the emit step):
retain (areebbb, Apache-2.0) -> andmerge -> rankmerge (QV2 kit, Apache-2.0).  Text intermediates go to --work (a fast
local filesystem); the final circuit is written to --out-kmb.

usage: postpass.py --code CODE_DIR --official OFFICIAL --full FULL.kmb --work WORKDIR --out-kmb OUT.kmb [--report R.json]
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--code', type=Path, required=True)
ap.add_argument('--official', type=Path, required=True)
ap.add_argument('--full', type=Path, required=True)
ap.add_argument('--work', type=Path, required=True)
ap.add_argument('--out-kmb', type=Path, required=True)
ap.add_argument('--report', type=Path, default=None)
ap.add_argument('--max-hops', type=int, default=8)
a = ap.parse_args()
KM = a.official / 'kickmix'
sys.path[:0] = [str(KM), str(a.official / 'verifiers'), str(a.code)]
import kickmix as km
import retain, andmerge, rankmerge

sha = lambda p: hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()
T0 = time.time(); rep = {'full_sha256': sha(a.full)}
a.work.mkdir(parents=True, exist_ok=True)
kmx, kmx_ret, kmx_mf, kmx_rk = (a.work / n for n in ('dqi.kmx', 'dqi_ret.kmx', 'dqi_mf.kmx', 'dqi_rk.kmx'))
cd = km.Circuit.from_file(str(a.full), format='kmb'); cd.to_file(str(kmx), format='kmx')
NQ, NB, T_STATIC = cd.num_qubits, cd.num_bits, cd.operation_statistics().num_toffoli_like; del cd
print('kmx written', round(time.time() - T0), flush=True)
occ, idle, n = retain.scan(str(kmx), retain.read_registers(str(kmx)))
repl, post, st = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n, extra=[], max_hops=a.max_hops)
del occ, idle
retain.rewrite(str(kmx), str(kmx_ret), repl, post); os.remove(kmx)
print('retain done', st, round(time.time() - T0), flush=True)
chosen, mcen = andmerge.plan(str(kmx_ret))
merged = andmerge.apply(str(kmx_ret), chosen, str(kmx_mf)); os.remove(kmx_ret)
rep.update(andmerge=dict(census=mcen, toffolis_removed=merged))
edits, rcen = rankmerge.plan(str(kmx_mf))
rk = rankmerge.apply(str(kmx_mf), edits, str(kmx_rk)); os.remove(kmx_mf)
rep.update(rankmerge=dict(census=rcen, toffolis_removed=rk))
cr = km.Circuit.from_file(str(kmx_rk), format='kmx'); a.out_kmb.parent.mkdir(parents=True, exist_ok=True)
cr.to_file(str(a.out_kmb), format='kmb')
rep.update(unretained_qubits=NQ, unretained_static_toffoli_like=T_STATIC, retention=st, qubits=cr.num_qubits,
           static_toffoli_like=cr.operation_statistics().num_toffoli_like, output_sha256=sha(a.out_kmb),
           seconds=round(time.time() - T0, 1))
del cr; os.remove(kmx_rk)
if a.report: a.report.write_text(json.dumps(rep, indent=1) + '\n')
print('BUILT', json.dumps(rep), flush=True)
