# SPDX-License-Identifier: Apache-2.0
"""Offline reconciliation of component ledgers and result inventories."""
from pathlib import Path
import math, json, os, re, hashlib, ast
from collections import Counter
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
root=Path(__file__).resolve().parents[1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
rec={p.stem:get(p)['VERIFIED'] for p in (root/'receipts').glob('*.json')}
for a in ('neon_phase','neon_geometry','neon_moments','neon_reversible','astra','fable'):
    assert sha(root/rec[a]['check'])==rec[a]['source_sha256']
assert rec['unit_derivative']['cohort_SHA256']==rec['obstructions']['shared_cohort_SHA256']
assert rec['unit_derivative']['n']==rec['obstructions']['n']==102400
assert rec['scan']['cohorts']==rec['scan_field']['cohorts']==rec['scan_scaled']['cohorts']
p=rec["scan_field"];s=rec["shear"];d=rec['degree']
assert p['random_n']==s['weighted']==102400 and p["additional_directed_n"]==s['directed']==40
for scan in [rec['scan'],p,rec['scan_scaled']]:
    assert scan['input_or_reset_errors']==scan['phase_errors']==scan['HMR_coefficient_errors']==scan['pointer_errors']==0
    assert scan['ledger']['T']==20125 and scan['ledger']['peak_local_Q']==861
    assert scan['ledger']['classical_bits_total']==49153
assert s["reference_is_classical"] and s['reference_from_syndrome_errors']==s["unpaid_packer_HMR"]==s['restoration_errors']==s["all_top_word_errors"]==0
assert s["last_exchange"]["errors"]==s["last_exchange"]["unpaid_HMR"]==0
assert d['forward_sum_min']==7922
def normalize(g):
    v=Counter()
    for name,q in g.items():
        v["CZ_IF" if name.startswith("CZ_IF") else "Z_IF" if name.startswith("Z_IF") else name]+=q
    return v
ops=normalize(p['ledger']['by_op'])
for direction in ("forward","reverse"):
    ops+=normalize(s['packing']['per_direction'])
    ops+=normalize(s['shear_per_direction'])
    ops+=normalize(s['last_exchange'][direction]['ops'])
T=ops['CCX']+ops['CSWAP']+ops['CCZ']
assert T==s['conditional_components_T']==220377 and ops['HMR']==24576
assert s['local_peak_Q_without_missing_exchanges']==877
peaks={key:v["peak_RSS_bytes"] for key,v in rec.items() if "peak_RSS_bytes" in v}
assert max(peaks.values())<400000000
R=rec['obstructions']['R0']
budget={q:290e9/R/q**2-T for q in (877,880,889)}
assert {str(q):v for q,v in budget.items()}==get(root/'receipts'/'shear.json')['PROJECTED']['combined_exchanges_T_exclusive']
coverage=get(root/"SOURCES.json")["VERIFIED"]
assert coverage["neon_distinct"]==39 and coverage["all_distinct"]==46
result={"CERTIFIED":{"scope":"archived #76 only. No official rerun","Q":889,"score_B":306.231705418,"official_errors":0,"official_shots":307200},
    "VERIFIED":{"scope":"non-overlapping modules of the field-indexed approach. 34 exchanges and their inverses remain unimplemented and unpriced.",
        "partial_T":T,"partial_q_peak":877,"classical_bits_in_known_modules":49153,"ops":dict(ops),
        "weighted_shots":102400,"directed":40,"hmr_coefficients_per_input":ops['HMR'],
        "hmr_coefficients_weighted":ops["HMR"]*102400,"reference_from_syndrome_errors":0,
        "max_saved_result_RSS_bytes":max(peaks.values()),"retained_test_RSS_bytes":peaks,
        "discarded_run":{"phase":"early scan implementation","peak_RSS_bytes":433811456,"over_limit":True,"used":False},
        "literature":coverage},
    "PROJECTED":{"combined_missing_T_exclusive":budget,"complete_T":None,"complete_Q":None,"score_B":None,
                 "net_gain":None,"build_eligible":False,"verified_submission":False}}
for f in [root/'RESULTS.md',root/'LITERATURE.md',*(root/'chair').glob('*.md')]:
    for href in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
        if href.startswith('https://'):continue
        pth=(f.parent/href.split('#')[0]).resolve()
        assert pth.is_relative_to(Path('D:/tri-model-blitz')) and pth.is_file(),(f,href)
for src in root.rglob('*.py'):
    source=src.read_text(encoding='utf-8-sig')
    assert "SPDX-License-Identifier: Apache-2.0" in source
    ast.parse(source)
(root/'RESULTS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
files=sorted((f for f in root.rglob('*') if f.is_file() and f.suffix in {'.py','.cpp','.ps1','.md','.json'} or f.is_file() and f.name in ('NOTICE','LICENSE')),key=lambda f:f.as_posix())
manifest=''.join(sha(f)+'  '+f.relative_to(root).as_posix()+'\n' for f in files)
(root/'RESEARCH.sha256').write_text(manifest,encoding='utf-8',newline='\n')
print("VERIFIED manifest",len(files),"local links, per-op ledger",dict(ops),"HMR signs",ops["HMR"]*102400,"max retained RSS",max(peaks.values()))
print("PROJECTED caps",budget)

