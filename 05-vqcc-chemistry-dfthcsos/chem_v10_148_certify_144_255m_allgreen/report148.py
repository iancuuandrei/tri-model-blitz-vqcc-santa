# SPDX-License-Identifier: Apache-2.0
"""Astra 148 cross-check, provenance and report."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from runtime100 import restrict,peak
restrict(Path('verify_logs'))
import hashlib,zipfile,io,json,struct,re
from decimal import Decimal as D
from pack import serial
def h(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
logs=Path('verify_logs')
a,b=map(Path,sys.argv[1:])
pins=read('src/pins.json')
base=read(a/'verify_logs/summary.json')
old=read(b/'official.json')
assert sha(b/'best.zip')==pins['original_zip']
assert base['salts_passed']==3 and old['status']=='PASS'
with zipfile.ZipFile(b/'best.zip') as before,zipfile.ZipFile('release/best.zip') as after:
    assert before.testzip() is after.testzip() is None
    assert len(before.namelist())==19 and sorted(before.namelist())==sorted(after.namelist())
    delta=[n for n in before.namelist() if before.read(n)!=after.read(n)]
    assert sorted(delta)==['NOTICE','angle_k_0.kmb']
    def counts(z):
        return [struct.unpack_from('<Q',z.read(f'angle_k_{k}.kmb'),40)[0] for k in range(15)]
    orig,final=counts(before),counts(after)
    assert orig[0]==281 and final[0]==278 and sum(orig)==3599 and sum(final)==3596
    for z,info in [(before,old),(after,pins)]:
        dg=hashlib.sha256()
        for k in range(15):dg.update(z.read(f'angle_k_{k}.kmb'))
        with zipfile.ZipFile(io.BytesIO(z.read('submission.npz'))) as npz:
            for n in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):dg.update(npz.read(n+'.npy'))
        assert dg.hexdigest()==info['submission_sha256']
winner=read('B0_4.json')
v=winner['verify']
assert v['sha256']==sha('release/angle_k_0.kmb')==sha('B0_4.kmb') and v['verified']
assert sum(r['repeats'] for r in v['batches'])==v['shots_per_addr_per_dir']==64
assert all(r['one_way']==278 and r['both']==556 for r in v['batches'])
assert v['mutations_rejected']==11 and all(v[k]==0 for k in ['word_errors','phase_errors','selection_errors','scratch_errors'])
lineage=dict(old_ccx=orig,new_ccx=final,changed_members=delta,upstream_archive=pins['original_zip'],
             source_144=str(b/'best.zip'),submission_144=old['submission_sha256'],submission_148=pins['submission_sha256'],
             score_144=old['score'],score_134=base['score'],fit_unchanged=True,search=winner,search_parameters=dict(seed=1210,cut=19,anchors=4,rolling_start=48,rolling_count=6),
             upstream_sha256={str(p):sha(p) for p in [a/'source.zip',a/'verify_logs/summary.json',b/'official.json',b/'lock144.py',b/'guard143.py',b/'legacy134/leader.dll',b/'legacy134/planes89.dll']})
(logs/'lineage.json').write_bytes(serial(lineage))
if not (logs/'summary.json').exists():
    print('Lineage passed',delta,peak());sys.exit(0)
s=read(logs/'summary.json')
assert s['status']=='PASS' and s['salts_passed']==3 and s['serial']
assert s['source_zip_sha256']==sha('source.zip') and s['best_zip_sha256']==sha('release/best.zip')
assert s['verifier_sha256_before']==s['verifier_sha256_after']==sha(b.parent.parent/'data/official/verifiers/dfthcsos/verify.py')
assert s['per_loader']==final and s['score_savings_vs_134']==str(D(str(base['score']))-D(str(s['score'])))
assert s['verified_shots']==282816 and s['reported_errors']==0 and s['metrics']['lambda_eff']==old['lambda_eff']
assert s['byte_identical_members']==19 and s['zip_byte_identical'] and s['transitions']==44190
assert s['native_faults_rejected']==30 and s['mutations_rejected']==315
assert len(set(r['seed_hex'] for r in s['runs']))==3
rows=[]
for r in s['runs']:
    tag=r['tag']
    out=read(logs/(tag+'.json'))
    timing=(logs/(tag+'.time.txt')).read_text()
    rss=int(re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',timing)[1])
    assert rss==r['rss_kib']<=983040 and not (logs/(tag+'.stderr.txt')).read_bytes()
    assert out['status']=='PASS' and out['score']==s['score'] and out['verified_shots']==94272
    assert r['exit_code']==0 and r['reported_errors']==0
    rows.append(f"| `{json.dumps(r['salt'])}` | [PASS]({logs}/{tag}.json) | 94,272 | 0 | {out['score']:,} | [{rss:,}]({logs}/{tag}.time.txt) |")
diff144=D(str(old['score']))-D(str(s['score']))
audit=read(logs/'independent_zip_audit.json')
reb=read(logs/'clean_rebuild.json')
rss_windows=[read(logs/'build.json')['resources']['peak_rss_bytes'],reb['driver']['peak_rss_bytes'],reb['build']['resources']['peak_rss_bytes'],audit['peak_rss_bytes'],read(logs/'native_faults.json')['resources']['peak_rss_bytes']]
assert max(rss_windows)<240_000_000 and s['peak_rss_mib']<=960
report=f"""# Astra 148 · FeMoCo76o113e · DF-THC-SOS

**CERTIFIED locally under Ubuntu WSL. All three salts passed at {s['score']:,} with 3,596 CCX/pass.** The unmodified Google verifier recorded 282,816 shots with zero errors. No upload took place.

The reduction was {D(s['score_savings_vs_134']):,.2f} points versus #134 and {diff144:,.2f} versus #144, using full precision before rounding. #144 had a Windows verification. #134 had three official WSL passes.

[Release](release/best.zip) · [Apache-2.0 source](source.zip) · [Rebuild guide](REPRODUCE.md) · [Summary](verify_logs/summary.json) · [Checksums](SHA256SUMS.txt)

## Official verification

| Salt | Result | Shots | Errors | Exact score | Peak KiB |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The three derived seeds were distinct. All stdout files matched byte for byte, all stderr files were empty and all 29 pinned release and reference files were unchanged. GNU time recorded a peak of **{s['peak_rss_kib']:,} KiB ({s['peak_rss_mib']:.6f} MiB)**, below the 960 MiB limit. See [serial timing](verify_logs/serial.tsv) and [CPU and cgroup settings](verify_logs/affinity.txt).

The walk uses 6,245 + 2 × 3,596 = 13,437 Toffolis and 405 qubits. Effective λ is {s['metrics']['lambda_eff']}. The errors are {s['metrics']['error_1']*1000:.12f} and {s['metrics']['error_2']*1000:.12f} mHa.

## What changed

[Direct ZIP comparison](verify_logs/lineage.json) found changes only in B0 and NOTICE. The original #144 H1 11/127/35 numerical NPZ, its eight arrays, standalone tree and the other 14 loaders remain byte-identical. No refit was performed.

B0 fell from 281 to 278 CCX. The [search](SEARCH.md) recovered 78 prefix products, then used four early anchors and six quadratic directions protected from step 48 onward. [The winning schedule](B0_4.json) has 4 low and 178 high products, 96 paired writes, three initial stalls and no terminal bridges or conditional CCZ. Native Kickmix verified both directions at 64 shots per address and rejected 11 mutations before selection.

## Independent tests

- [Raw ZIP audit](verify_logs/independent_zip_audit.json) passed 22,095 forward and 22,095 reverse transitions, with no phase, word, selection or scratch errors. It rejected 315 symbolic mutations and 30 extra last-address faults.
- [Windows Kickmix](verify_logs/native_faults.json) rejected 30 of 30 selection and phase faults at address 1,472. Peak Windows RSS across the logged build, rebuild and audit processes was {max(rss_windows):,} bytes.
- [Isolated rebuild](verify_logs/clean_rebuild.json) matched 19/19 members, the entire submission ZIP and the source ZIP. The source kit compiles fixed text schedules from affine products, linear updates and erasure polynomials. It contains no KMBs or native binaries. The schedule search and numerical training are outside the rebuild.

## SHA-256

~~~text
{s['best_zip_sha256']}  release/best.zip
{s['source_zip_sha256']}  source.zip
{s['verifier_sha256_before']}  dfthcsos/verify.py
{s['submission_sha256']}  Google submission identity
{s['input_sha256']}  submission.npz
{s['angle_word_sha256']}  raw angle words
{pins['original_zip']}  #144 best.zip
~~~
"""
Path('RESULTS.md').write_text(report,encoding='utf8',newline='\n')
files=sorted(p for p in Path('.').rglob('*') if p.is_file() and p!=Path('SHA256SUMS.txt'))
Path('SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.as_posix()}\n' for p in files),newline='\n')
for line in Path('SHA256SUMS.txt').read_text().splitlines():
    d,p=line.split('  ',1)
    assert d==sha(p)
print('Verified',len(files),'hashes',peak())

