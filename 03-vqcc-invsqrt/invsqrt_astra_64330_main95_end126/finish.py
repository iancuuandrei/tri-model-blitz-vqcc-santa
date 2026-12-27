# SPDX-License-Identifier: Apache-2.0
"""Collect the frozen evidence, bind all assertions to the selected hashes."""
from pathlib import Path
import hashlib,json,zipfile,shutil,csv
root=Path(__file__).resolve().parent
src=root/'source'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(n):return json.loads((root/n).read_text())
def body(n,text):(root/n).write_text(text,encoding='utf8',newline='\n')
def put(n,obj):body(n,json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def copy(p,q):
    if q.exists():
        assert q.read_bytes()==p.read_bytes(),q
    else:
        q.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,q)
for d in ('output','alternative'):
    for p in (src/d).iterdir():
        if p.is_file() and p.suffix in ('.kmx','.kmb','.json'):
            copy(p,root/d/p.name)
for f in ('METHOD.md','README.md','NOTICE','LICENSE','expected.sha256'):
    copy(src/f,root/f)
rebuild=get('rebuild_receipt.json')
vq=get('output/vqk.json')
data=get('output/build.json')
domain=get('output/domain.json')
sign=get('output/measurement_proof.json')
affine=get('output/affine_proof.json')
activation=get('output/alloutcome.json')
ledger=get('output/stages.json')
comparison=get('output/comparison.json')
base=get('baseline/vqk.json')
alt=get('alternative/vqk.json')
cost=ledger['expected_score']
assert rebuild['zip_sha256']==sha(root/'source.zip') and rebuild['byte_identical']
for s,v in rebuild['verified_files'].items():
    assert sha(root/'output'/s)==v
assert vq['status']=='PASS' and vq['num_qubits']==36 and vq['run']['threads']==2
assert vq['verified_shots']==domain['rows']==sign['domain']==activation['n_rows']==affine['rows']==3133452
assert not vq['failed_shots'] and not domain['phase_mismatches'] and not domain['mask_mismatches'] and not any(domain['carry_exception_hits'].values())
assert sign['measurements']==1282 and sign['result'].startswith('all measured sign coefficients vanish')
assert vq['circuit_sha256']==data['kmb_sha256']==ledger['kmb_sha256']==sha(root/'output/invsqrt.kmb')
assert sha(root/'output/invsqrt.kmx')==sign['kmx_sha256']==affine['kmx_sha256']==domain['kmx_sha256']==data['kmx_sha256']
assert activation['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not activation['uncovered_targets'] and not activation['targets_skipped']
assert activation['parent']==data['raw_sha256'][:12] and activation['child']==data['kmx_sha256'][:12]
assert base['circuit_sha256']==sha(root/'baseline/invsqrt.kmb')
assert alt['status']=='PASS' and alt['circuit_sha256']==rebuild['alternative_sha256']==sha(root/'alternative/invsqrt.kmb')
assert get('clean/output/vqk.json')['score']==vq['score']
assert vq['score']>62965.17
with zipfile.ZipFile(root/'source.zip') as z:
    assert not any(n.lower().endswith(('.kmx','.kmb','.json','.npz','.dll','.exe','.pyc')) for n in z.namelist())
    assert all(n in z.namelist() for n in ('LICENSE','NOTICE','MANIFEST.sha256'))
measured={p.name:get(p)['peak_working_set_bytes'] for p in (root/'receipts').glob('*.json')}
assert max(measured.values())<=2147483648 and activation['peak_rss_kib']<=2**21
summary=dict(status='GATE_1_PASS_TARGETS_MISSED',Q=36,m=7,field=24,
     source=rebuild['zip_sha256'],reference_digest=base['circuit_sha256'],
     comparison_source='Supplied FORENSICS.md aggregate inference only',
     kmb_sha256=vq['circuit_sha256'],kmx_sha256=data['kmx_sha256'],
     reference_score=base['score'],score=vq['score'],expected_score=cost,improvement=base['score']-vq['score'],
     observed_mean_toffolis=vq['toffoli_count'],expected_mean_toffolis=ledger['expected_toffolis'],
     targets=[dict(score=t,reached=vq['score']<t,points_over=vq['score']-t,
                   savings_needed_at_fixed_phase=(cost-t)/36) for t in (62965.17,58597.44,57800)],
     local_gates=dict(exhaustive_vqk=vq['verified_shots'],failed_shots=0,
           measured_signs=sign['measurements'],residual_signs=0,
           phase_mismatches=0,mask_mismatches=0,
           qhdl_alloutcome=activation['verdict'],uncovered_targets=0,targets_skipped=0,
           verified_affine_equalities=affine['verified_affine_equalities'],
           full_rebuild_equal=rebuild['byte_identical']),
     official=dict(trigger=62965.17,triggered=False,salts_run=0,receipts=[],
                 reason='No submitted candidate crossed the requested first cost gate. No official validation claim.'),
     flags=dict(L='GREEN',G='GREEN',X='GREEN',O='GREEN',V='NOT_TRIGGERED'),uploaded=False,
     memory=dict(scope='Peak per measured native build or validation process. Separate WSL activation check.',
                 native_peak_bytes=max(measured.values()),native_process_peak_bytes=measured,
                 activation_rss_kib=activation['peak_rss_kib']),
     alternative=dict(score=alt['score'],kmb_sha256=alt['circuit_sha256'],regular_rows_at_9_5=12,
                      net_extra_products=26.75))
put('verification.json',summary)
with (root/'directions.csv').open('w',encoding='utf-8-sig',newline='') as h:
    writer=csv.writer(h);labels=('reference','current','V30','delta_reference','delta_V30')
    writer.writerow(['stage']+[label+'_'+c for label in labels for c in ('forward','reverse','sum')])
    for s in comparison['stages']:writer.writerow([s['stage']]+[s[label][c] for label in labels for c in ('forward','reverse','sum')])
files=['directions.csv','METHOD.md','README.md','verification.json','rebuild_receipt.json','LICENSE','NOTICE','expected.sha256','source.zip.sha256']
for d in ['output','receipts','alternative']:
    files+=sorted(p.relative_to(root).as_posix() for p in (root/d).iterdir() if p.is_file())
files+=['baseline/vqk.json','baseline/stages.json','clean/output/vqk.json','clean/alternative/vqk.json']
out=root/'evidence.zip'
if not out.exists():
    with zipfile.ZipFile(out,'x') as z:
        for n in sorted(files):
            info=zipfile.ZipInfo(n,(2026,12,26,0,0,0))
            z.writestr(info,(root/n).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
with zipfile.ZipFile(out) as z:
    assert not z.testzip() and sorted(z.namelist())==sorted(files)
    assert all(z.read(n)==(root/n).read_bytes() for n in files)
files=['source.zip','evidence.zip']+files
body('SHA256SUMS.txt',''.join(f'{sha(root/n)}  {n}\n' for n in files))
body('PATHS.txt',''.join(str(root/n)+'\n' for n in files+['SHA256SUMS.txt','PATHS.txt']))
print(summary)
print('zip',sha(out),'files',len(files))
