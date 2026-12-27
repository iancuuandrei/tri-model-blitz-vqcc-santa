# SPDX-License-Identifier: Apache-2.0
"""Record evidence identities. These are provenance inputs only."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
T=R.parents[2]
A=T/'00-alphaevolve-arena'
P=A/'research/kaggle_public_sota'
S=A/'research/sota_repos'
J=S/'jakedamico-vqcc/docs/dqi'
E=R.parent
imported=json.loads((R/'parent_source.json').read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
claims=[
(P/'vqcc_qcc-33-795-open-challenge-falsification-ledger.md','maoxin123','15–21, 30–38, 66–68','M15 and M28 qualification, stage figures, hardware thresholds'),
(P/'vqcc_qcc-past-the-one-norm-kink-lb-33-9532.md','goodpjw2008','3–7','Hybrid V13, f49a1192, e00da566 and OpenSalt'),
(P/'vqcc_vqcc-33-643-explained-circuits-costs-lineage.md','banany338','7–14, 44–52','Lineage and eight additional test draws'),
(J/'headroom.md','Jake Damico','134–166','Historical decomposition, distinct circuit'),
(J/'public.md','Jake Damico','1–40','Dates and measurement of 3fb3bafb43fe'),
(J/'kit-algebra.md','Jake Damico','134–186, 380–455','Algorithm and boundary conventions'),
(J/'kit-convert.md','Jake Damico','22–41, 291–335','Converter analysis of earlier public kit'),
(S/'shreyansh-vqcc/competition/RESEARCH_2026-12-24.md','Shreyansh','29–40','Cached product experiment and measured difference'),
(S/'shreyansh-vqcc/competition/decoder_cache.py','Shreyansh','coordinates, output_images, pull_back','Independent column compression concept'),
(S/'manwithacat-tools/docs/agent-circuit-tools.md','James Barlow','19–23, 58–72','Verification tiers and local IR optimizer'),
(S/'manwithacat-stainless-steel-rat/ssr/proofs/DQIFourProduct.lean','James Barlow','1–21','GF(8) conditional primitive contract'),
(A/'sota_infra/SOTA_INFRA.md','Arena','12–32, 80–90','Local toolchain and resource guidance'),
(E/'dqi_astra_q889_grand_fusion/METHOD.md','Arena','full','Parent arithmetic, source, limitations'),
(E/'dqi_astra_q889_grand_fusion/results.json','Arena','resources, verified','Baseline identity, stage regions and official counts'),
(E/'dqi_astra_q889_grand_fusion/source.zip','Arena','source only','Pinned parent build'),
(E/'gf2_rank_forge_neon/RESULTS.md','Arena','executive summary','Basis witnesses and scan estimates'),
(E/'dqi_neon_clean_q890/kernels/fast_inv12.py','Arena','source and tests','59-gate reciprocal'),
(E/'gf2_rank_forge_neon/wave2_multiout/emit_and_verify_wave2.py','Arena','172–245','Source identities for jets and Frobenius powers'),
]
items=[dict(path=str(p),source=name,location=section,reason=reason,sha256=sha(p))for p,name,section,reason in claims]
d=dict(records=items,parent_source=imported['parent'],stack_source_files=json.loads((R/'stack_source.json').read_text()),
       control_sha256='5b53c3b04bfb035ae08fbf52ed40dd2128c322f84ccc1f7c7e11c72b9bdc7bac',
       controls_source='source.zip of local Grand Fusion',additional_implementation=str(E/'dqi_astra_313b_to_sub295b'),
       third_party_gate_streams_loaded=False,network_submission=False)
(R/'source_history.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')

