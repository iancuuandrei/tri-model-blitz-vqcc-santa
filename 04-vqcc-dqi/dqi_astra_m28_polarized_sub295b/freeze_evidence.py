# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
proj=r.parents[1]
research=proj.parent/'00-alphaevolve-arena/research'
repos=research/'sota_repos'
sources=[
 (research/'kaggle_public_sota/vqcc_qcc-33-795-open-challenge-falsification-ledger.md','lines 15 to 21, 66 to 73, 123','M15/M28 evidence'),
 (repos/'acceleratorer-vqcc/src/dqi/qv2_m4/kit/repo/tools/dqi_pair_v12/confluent_ext.py','joint_half and prefix','confluent query ordering'),
 (repos/'acceleratorer-vqcc/src/dqi/pro_q2_897/exp/decoder/extract.py','constants and initial map','alternative conjugate nodes'),
 (repos/'acceleratorer-vqcc/src/dqi/pro_q2_897/final_decoder/conversion.py','predicate cache and threshold','short-Hankel alternative'),
 (repos/'jakedamico-vqcc/docs/dqi/headroom.md','lines 20 to 55','early 900-qubit profile'),
 (repos/'jakedamico-vqcc/docs/dqi/public.md','section 5','source and netlist distinctions'),
 (repos/'jakedamico-vqcc/docs/dqi/kit-algebra.md','sections 5, 9 and 10','monic interface and limits'),
 (repos/'jakedamico-vqcc/docs/dqi/kit-convert.md','sections 1 and 6','scalar Euclidean converter'),
 (repos/'shreyansh-vqcc/competition/RESEARCH_2026-12-24.md','lines 29 to 41','cache timing and sample failures'),
 (repos/'manwithacat-voodoo/build/build_dqi.sh','header','v12 and inverse-19 lineage'),
 (repos/'google-vqcc-compilers/src/dqi_full_decoder.py','header','BM and Forney cost model'),
 (repos/'google-vqcc-compilers/src/cirq_gf2_tower.py','_toom4_quartic_terms','42-term multiplier'),
 (r.parent/'dqi_neon_elliptic_sub300b/THEOREM_POLARIZED_GF16_R5.md','sections 2 to 4','V2 pencil construction'),
 (r.parent/'dqi_neon_elliptic_sub300b/stack/local/out.resources.json','stages','330565 static control'),
 (r.parent/'dqi_neon_elliptic_sub300b/receipts/wave3_v2/sweep.json','three engine draws','V2 mean'),
 (r.parent/'dqi_astra_q900_17k_gap/width_stages.csv','combined Q889','arithmetic correction'),
 (r.parent/'dqi_astra_q900_17k_gap/METHOD.md','distinguishing public results','historical accounting'),
 (r.parent/'dqi_astra_extract_10k_sub304b/ANATOMY.md','all four stages','return costs and widths'),
 (r.parent/'dqi_astra_blitz_polarized_sub290b/METHOD.md','charged cost','blitz integration'),
]
for name in ['grand_v2_kernels.py','fused_converter.py','hoist_pa.py','anon_storage.cc']:
 sources.append((r.parent/'dqi_astra_blitz_polarized_sub290b/release/04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap'/name,'source','Arena adaptation'))
records=[]
for path,section,role in sources:
 data=path.read_bytes();data.decode('utf-8')
 records.append(dict(path=path.relative_to(proj.parent).as_posix(),sha256=hashlib.sha256(data).hexdigest(),section=section,role=role))
(r/'focus/SOURCES.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('Source records',len(records))

