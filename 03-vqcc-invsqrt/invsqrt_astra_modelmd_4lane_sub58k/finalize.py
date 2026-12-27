# SPDX-License-Identifier: Apache-2.0
"""Collect evidence for this local run without changing the circuits or official receipts."""
from pathlib import Path
import math,hashlib,shutil,json,statistics,csv,zipfile,sys
from datetime import datetime,timedelta
base=Path(__file__).parent.resolve()
here=base/'src'
out=base/'out'
check=here/'output'
official=check/'official'
arena=base.parents[2]/'00-alphaevolve-arena'
prj=base.parents[1]
old=base.parent/'invsqrt_astra_64960_to_sub57k'
def get(p):return json.loads(p.read_bytes())
def put(p,d):p.write_bytes((json.dumps(d,indent=2)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(s,p):p.write_bytes(s.encode('utf-8'))
def copy(a,b):
    b.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(a,b)
    assert a.read_bytes()==b.read_bytes()
screen=get(check/'vqk.json')
rebuild=get(base/'rebuild_receipt.json')
audit=get(base/'independent.json')
prev=get(old/'output/vqk.json')
roll=get(check/'stages.json')
bs=get(check/'measurement_proof.json')
ar=get(check/'affine_proof.json')
domain=get(check/'domain.json')
ao=get(check/'alloutcome.json')
digest=sha(check/'invsqrt.kmb')
assert sha(base/'source.zip')==rebuild['source_zip_sha256']==audit['source_sha256']
assert screen['circuit_sha256']==rebuild['identical_files']['invsqrt.kmb']==audit['kmb_sha256']==roll['kmb_sha256']==digest
assert prev['circuit_sha256']==sha(base/'parent26/output/invsqrt.kmb')
assert bs['kmx_sha256']==ar['kmx_sha256']==domain['kmx_sha256']==sha(check/'invsqrt.kmx')
assert bs['domain']==ar['rows']==domain['rows']==ao['n_rows']==screen['verified_shots']==3133452
assert bs['result'].startswith('all measured sign coefficients vanish')
assert not domain['phase_mismatches'] and not domain['mask_mismatches']
assert ao['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not ao['targets_skipped'] and not ao['uncovered_targets']
assert screen['status']=='PASS' and not screen['failed_shots'] and screen['run']['threads']==2
assert int(audit['dynamic_toffolis'])==roll['expected_toffolis']
files=['invsqrt.kmb','invsqrt.kmx','parent.kmx','vqk.json','build.json','stages.json','domain.json','measurement_proof.json','alloutcome.json','affine_proof.json']
for f in files:copy(check/f,out/f)
for f in ('rebuild_receipt.json','independent.json','sensitivity.json','zero_junk_refit.json'):copy(base/f,out/f)
copy(base/'parent26/output/stages.json',out/'parent26_ledger.json')
copy(old/'output/vqk.json',out/'parent26_original_vqk.json')
copy(here/'tmp/active.json',out/'angle_support.json')
source_files=[old/'source.zip',old/'METHOD.md',arena/'research/sota_repos/jakedamico-vqcc/docs/invsqrt/model.md',base.parent/'invsqrt_astra_blitz_competitor_sub54k/FORENSICS.md',
 prj/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py',prj/'data/official/kickmix/kickmix.so',arena/'research/sota_repos/jakedamico-vqcc/build/clang-release/vqk',arena/'research/sota_repos/manwithacat-tools/scripts/qhdl_alloutcome.py',arena/'research/sota_repos/manwithacat-tools/scripts/qhdl_bitsim.py']
put(out/'provenance.json',{str(f):sha(f) for f in source_files})
assert sha(source_files[-2])==ao['tool_sha256']
def group(obj,name):
 seq=[q for q in obj['stages'] if q['stage'] in name]
 return tuple(sum(q[k] for q in seq) for k in ('forward','reverse','expected'))
groups=dict(NORM=['NORM'],ROOT=['ROOT'],CENTRE=['CENTRE'],DIV1=['DIV1','DIV1_LOW'],DIV2=['DIV2','DIV2_LOW'],
 HO=['FIVE','LIFT','RECOVER'],MAIN=['BM_HEAD','BM','BM_TAIL'],END_scale=['END','FOLD_K'])
ref1=[(46,37.49),(35,35),(9,9),(150,182.5),(122,121),(57,86.63),(188,219.65),(133,0)]
ref2=[(46,37.78125),(35,35),(9,9),(150,182.5),(121,120),(56,64),(185,212.375),(126,0)]
with (out/'ledger.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['stage']+[tag+'_'+key for tag in ('candidate','parent26','model19ac_est','V30_est') for key in ('forward','reverse','total')]+['delta_vs_parent','delta_vs_19ac','delta_vs_V30'])
 for (stage,components),r1,r2 in zip(groups.items(),ref1,ref2):
    a=group(roll,components);p=group(get(out/'parent26_ledger.json'),components)
    w.writerow([stage,*a,*p,*r1,round(sum(r1),6),*r2,round(sum(r2),6),a[2]-p[2],round(a[2]-sum(r1),6),round(a[2]-sum(r2),6)])
if '--screen' in sys.argv:
    print('Local evidence assembled',digest)
    sys.exit(0)
summary=get(official/'summary.json')
assert summary['complete'] and summary['total_shots']==601622784 and summary['circuit_sha256']==digest
assert len(summary['results'])==3 and len(set(v['salt'] for v in summary['results']))==3
rows=[];end=None;peak=0
for i,r in enumerate(summary['results']):
 receipt=get(official/f'command_{i}.json')
 results=get(official/f'verify_{i}.json')
 assert results=={k:v for k,v in r.items() if k!='salt'}
 assert r['status']=='PASS' and r['verified_shots']==200540928 and r['num_qubits']==36
 assert r['circuit_sha256']==receipt['circuit_sha256']==digest and r['salt']==receipt['salt']
 assert math.isclose(r['score'],(r['toffoli_count']+roll['rotation_equivalents']+r['t_count']/4)*36,abs_tol=1e-6)
 assert receipt['verifier_sha256']==sha(source_files[4]) and receipt['engine_sha256']==sha(source_files[5])
 assert receipt['returncode']==0 and len(receipt['cpus'])==2 and receipt['peak_rss_kib']<1048576
 cmd=receipt['cmd']
 for flag,v in [('--max-workers','2'),('--n-p','10'),('--shots-per-x','64'),('--salt',r['salt'])]:assert cmd[cmd.index(flag)+1]==v
 start=datetime.fromisoformat(receipt['started'])
 if end is not None:assert start>=end-timedelta(seconds=1)
 end=start+timedelta(seconds=receipt['elapsed'])
 peak=max(peak,receipt['peak_rss_kib'])
 rows.append(f"| {r['salt']} | {r['verified_shots']:,} | {r['toffoli_count']:.9f} | {r['score']:,.9f} | {receipt['peak_rss_kib']:,} |")
assert summary['score_mean']==statistics.mean(v['score'] for v in summary['results'])
for f in official.iterdir():
 if f.is_file():copy(f,out/'official'/f.name)
report=f"""# Local certification

All three serial salts passed on the same 36-qubit circuit. The mean official score was **{summary['score_mean']:,.9f}** across {summary['total_shots']:,} shots. The worst salt scored {summary['score_max']:,.9f}. This misses the first target of 62,965.17 by {summary['score_mean']-62965.17:,.4f} points on the mean. It remains above 60,000, 58,597.44 and 58,000.

| Salt | Shots | Mean Toffolis | Official score | Peak RSS KiB |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The unmodified Google verifier was invoked with --max-workers 2 and affinity restricted to two CPUs. Each run used 64 shots per input. The first salt began after the independent checks and clean rebuild. These extra receipts document the best available candidate despite the missed score threshold. Raw verifier outputs, timings, commands and digests are under out/official. This is a local verification result. No Kaggle upload was made.

The full-domain vqk screen scored {screen['score']:,.9f}, improving on the supplied #26 receipt by {prev['score']-screen['score']:,.9f}. The independent branch proof checked {bs['measurements']:,} measurements and {bs['assignments_checked']} assignments over {bs['conditional_intervals']} repair intervals with zero residual signs. The activating-sample comparison covered every legal input in four batches. A separate integer oracle found no rotation-mask, phase or restoration mismatch. Regeneration after archive extraction reproduced the KMB, text, unsimplified parent and directional ledger byte for byte.

## What limited the score

The local cyclic router already leaves low sign copies. Suppressing them changes 598,060 local words. Holding our angles fixed then produces eight violations. Re-solving all 33 angles on that hypothetical basis gives a positive integer margin of 69,363,100, worth about 0.44 Toffoli equivalents before accounting for any extra routing. Simply setting k to eight on the three k = 10 inputs fails all three with our arithmetic. The 19ac description explicitly exempts those rows from its word identity. Neither test represents a verified alternate circuit.

The full-domain checks covered all 447,326 reachable encoded quotients and 113 carry addresses. The first two MAIN rows were additionally checked on every one of 1,024 high-bit combinations. Of 1,614 static product gates, 1,439 are unconditional, 153 have probability one half and 22 have probability one quarter. This gives a mean of 1,521 independently of the stage ledger. At the observed phase charge, passing 62,965.17 requires another 8.148 expected Toffolis. A score below 58,000 requires a further 146.069 expected Toffolis from this build.

## SHA-256

| File | Digest |
|---|---|
| source.zip | `{sha(base/'source.zip')}` |
| out/invsqrt.kmb | `{digest}` |
| out/invsqrt.kmx | `{sha(out/'invsqrt.kmx')}` |
| Google verifier | `{sha(source_files[4])}` |
| Official Kickmix | `{sha(source_files[5])}` |

"""
dump(report+(base/'verified/METHOD.md').read_text(encoding='utf-8'),base/'METHOD.md')
put(base/'verification.json',dict(circuit_sha256=digest,source_sha256=sha(base/'source.zip'),verified_shots=summary['total_shots'],
 score_mean=summary['score_mean'],score_max=summary['score_max'],peak_rss_kib=peak,vqk=screen['score'],expected=roll['expected_score'],
 verified_salts=3,passes_all_salts=True,beats_62965_17=summary['beats_62965_17'],beats_58597_44=summary['beats_58597_44'],uploaded=False))
lst=[base/f for f in ('METHOD.md','verification.json','audit_source.py','sensitivity.py','replay_archive.py','finalize.py')]+[p for p in out.rglob('*') if p.is_file()]
with zipfile.ZipFile(base/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(lst):z.write(p,p.relative_to(base).as_posix())
with zipfile.ZipFile(base/'evidence.zip') as z:assert z.testzip() is None
dump(''.join(f"{sha(p)}  {p.relative_to(base).as_posix()}\n" for p in sorted(lst+[base/'source.zip',base/'evidence.zip'])),base/'SHA256SUMS.txt')
print(report,flush=True)



