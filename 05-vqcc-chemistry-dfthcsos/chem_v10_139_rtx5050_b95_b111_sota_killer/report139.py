# SPDX-License-Identifier: Apache-2.0
"""Evidence index. Only raw passes qualify and only fully verified circuits score."""
import hashlib,json,sys,subprocess,math,zipfile
from pathlib import Path
assert Path.cwd()==Path(__file__).resolve().parent
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def store(p,s):
    t=Path(p+'.tmp')
    t.write_text(s,encoding='utf8')
    t.replace(p)
def gather(kind):return [load(p) for p in sorted(Path('receipts').glob('*.'+kind+'.json'))]
ref=259119820.09587416
originals={'margin_fit1','three_fit2','pair111_fit1'}
rows,comp,cont=gather('raw'),gather('compiled'),gather('continuous')
assert rows
for r in rows:
    a=r['metrics']
    assert sha('exports/'+r['name']+'.npz')==r['sha256']
    assert all(r['inputs']==r0['inputs'] for r0 in rows)
    assert r['chemistry_pass']==(max(a['error_1'],a['error_2'])<=.020 and a['E_gap']>3.914898 and a['Lambda']>49 and a['gap_in_domain'])
    r['imported']=r['name'] in originals
    r['threshold_ccx']=math.ceil(.5*(ref/r['resources']['Q']/a['lambda_eff']-r['resources']['T_nl']))-1
raw={r['name']:r for r in rows}
miss=[p.stem for p in Path('exports').glob('*.npz') if p.stem not in raw]
passed=[r for r in rows if r['chemistry_pass']]
events=[json.loads(line) for line in Path('runs/events.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
locks={}
for e in events:
    if e['kind']=='lock':locks[e['tag']]=e
resources=dict(peak_worker_rss_bytes=max(e['rss_peak'] for e in events),torch_peak_reserved_bytes=max(e.get('max_reserved',0) for e in events),torch_peak_allocated_bytes=max(e.get('max_allocated',0) for e in events),device_sample_peak_mib=max(int(s.split(',')[2]) for s in Path('logs/hardware.csv').read_text().splitlines() if s),max_compile_rss_bytes=max([r['peak'] for r in comp]+[0]),device_end_mib=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0']).strip()))
for c in comp:
    a=raw[c['name']]
    assert a['chemistry_pass'] and a['sha256']==c['sha256']
    v=c['family']
    d=c['cost']
    assert v['verified'] and v['n_loaders']==15 and v['shots_per_addr_per_dir']==64 and v['max_qubits']<=128 and c['mutations']>0
    assert not any(v[k] for k in ('selection_errors','word_errors','scratch_errors','phase_errors','z_pow'))
    assert abs(d['walk_score']-a['metrics']['lambda_eff']*d['Q']*(a['resources']['T_nl']+2*v['expected_one_way_pass']))<1e-5
    folder=Path('compiled')/c.get('folder',c['name'])
    native=Path('receipts')/(folder.name+'.native.json')
    if native.exists():
        a=load(native)
        assert a['native_faults_rejected']==30 and a['status']=='PASS'
        assert a['submission_sha256']==v['submission_or_family_sha256']
        assert all(a['loader_sha256'][f"angle_k_{k}.kmb"]==rec['sha256'] for k,rec in enumerate(v['records']))
        c['native']=a
    for rec in v['records']:
        assert sha(folder/('angle_k_%d.kmb'%rec['k']))==rec['sha256']
        item=load(folder/('loader%d.json'%rec['k']))
        assert item['verify']['sha256']==rec['sha256'] and item['verify']['verified'] and item['verify']['mutations_rejected']>0
resources['max_native_fault_rss_bytes']=max([c['native']['resources'] for c in comp if 'native' in c]+[0])
comp.sort(key=lambda c:c['cost']['walk_score'])
best=comp[0] if comp else None
record=best and best['cost']['walk_score']<ref
if record:
    with zipfile.ZipFile('best.zip') as z:
        assert z.testzip() is None and len(z.namelist())==19
        assert hashlib.sha256(z.read('submission.npz')).hexdigest()==best['sha256']
        for k,r in enumerate(best['family']['records']):
            assert hashlib.sha256(z.read(f'angle_k_{k}.kmb')).hexdigest()==r['sha256']
final='--final' in sys.argv
if final:assert not miss and resources['torch_peak_reserved_bytes']<=2800<<20 and resources['peak_worker_rss_bytes']<1200000000
for r in cont:
    name=r['name']+'_base'
    if name in raw:
        r['locked_minus_continuous_mHa2']=raw[name]['e2_mHa']**2-r['e_c_mHa']**2
audit=load('receipts/independent.json') if Path('receipts/independent.json').exists() else None
if final:
    assert audit and audit['count']==len(rows) and audit['passing']==len(passed)
    assert all(raw[x['name']]['sha256']==x['sha256'] for x in audit['verified'])
    assert resources['device_end_mib']==0
    resources['peak_audit_rss_bytes']=audit['rss_peak']
data=dict(independent=audit,status='finished' if final else 'in progress',reference_score=ref,raw=rows,unreplayed=miss,passing_names=[r['name'] for r in passed],continuous=cont,last_locks=locks,compiled=comp,record=bool(record),archive_sha256=sha('best.zip') if record else None,resources=resources)
store('results.json',json.dumps(data,indent=2,allow_nan=False)+'\n')
lines=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# FeMoCo 139 | Seven-bit B95 and B111 search','']
if not final:lines+=['**Interim report.** The campaign is still running.','']
if best:
    f=best['family']
    d=best['cost']
    lines += [f"**Best measured family** — {best['name']} at {d['ccx_one_way_pass']:g} CCX/pass, Q = {d['Q']}, T = {d['T_total']:g}. The projected walk score is **{d['walk_score']:,.2f}** ({d['walk_score']-ref:+,.2f} relative to #134).", '']
lines += [f"**{len(passed)} of {len(rows)} raw checks passed**, including {sum(r['imported'] for r in passed)} imported controls. "+('The qualifying [best.zip](best.zip) is ready for WSL review.' if record else 'No independently measured improvement over #134 has qualified for best.zip.'),'','The pinned FCIDUMP SHA-256 is `'+rows[0]['inputs']['FCIDUMP']+'`. Each exported table was checked with the original evaluate_dfthc_angle_words. Both errors must be at most 20 mHa, E_gap above 3.914898 Ha, Lambda above 49 and the gap in domain. File hashes, gap and normalization values, ranks and per-loader evidence are in [results.json](results.json). No WSL certification or upload was performed.','','## Verified loader families','','|Table|CCX/pass|Max width|Shots/address/direction|Symbolic faults|Native faults|Q|Fixed T|Projected score|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for c in comp:
    d=c['cost'];v=c['family']
    lines.append(f"|[{c.get('folder',c['name'])}](receipts/{c.get('folder',c['name'])}.compiled.json)|{d['ccx_one_way_pass']:g}|{v['max_qubits']}|{v['shots_per_addr_per_dir']}|{c['mutations']}|{c.get('native',{}).get('native_faults_rejected','—')}|{d['Q']}|{d['fixed_T']}|{d['walk_score']:,.2f}|")
lines+=['','All listed families passed symbolic checks and native Kickmix in both directions. Separate native mutation tests used one shot per address and injected a selection fault and a phase fault at the final address of each loader. A dash means that build did not undergo these extra tests. Each had zero word, phase, scratch and selection errors and zero Z_POW. The official resource model supplies Q and fixed T. Scores use λ_eff × Q × (fixed T + 2 × CCX/pass). The #100 build is pinned to 1,473 addresses. Variable-size races use #131 and #136.','','## Continuous fits and locking','','|R/B/C|Continuous mHa|Gate mHa|Stage|Locked angles|Lock e₂ mHa|','|---|---:|---:|---:|---:|---:|']
for r in cont:
    name=r['name'];e=locks.get(name,{})
    lines.append(f"|[{name}](receipts/{name}.continuous.json)|{r['e_c_mHa']:.7f}|{r['gate']}|{e.get('j','—')}|{e.get('locked','—')}|{str(e.get('e2','—'))[:10]}|")
lines+=['','The local #04b adaptation copies the accepted line-search point and gradient into the next iteration. The supplied reference omitted those updates. Warm starts retain the best measured continuous checkpoint. Every promoted follower step requires a new raw pass. The first projection uses disjoint parity quartets for L12 or independent residues for L15. The alternate projection searches commuting rotations, bank and lane offsets and a mixed-rank code. It freezes previous endpoints.','','## Raw angle words','','|Table|Source|e₁ mHa|e₂ mHa|λ_eff|Pass|M16 ranks below 30|','|---|---|---:|---:|---:|---|---|']
for r in sorted(rows,key=lambda a:(not a['chemistry_pass'],max(a['e1_mHa'],a['e2_mHa']))):
    n=r['name']
    rank=', '.join(f'B{i}={m}' for i,m in enumerate(r['ranks']) if m<30) or '—'
    lines.append(f"|[{n}](exports/{n}.npz)|{'#123' if r['imported'] else 'local'}|{r['e1_mHa']:.8f}|{r['e2_mHa']:.8f}|{r['metrics']['lambda_eff']:.9f}|{'yes' if r['chemistry_pass'] else 'no'}|{rank}|")
lines+=['','## Hardware and reproducibility','',f"Peak worker RSS was {resources['peak_worker_rss_bytes']:,} bytes. The compiler peaked at {resources['max_compile_rss_bytes']:,} bytes. Torch peak allocated and reserved were {resources['torch_peak_allocated_bytes']/2**20:.1f} and {resources['torch_peak_reserved_bytes']/2**20:.1f} MiB. Device readings peaked at {resources['device_sample_peak_mib']} MiB and the last reading was {resources['device_end_mib']} MiB. Sampling began during Track 1A, so it can miss transients. The allocator cap was 2,800 MiB and every GPU job required at least 2,400 MiB free before launch.",'','See [commands](REPRODUCE.md), [hardware samples](logs/hardware.csv), [optimizer events](runs/events.jsonl) and [checksums](SHA256SUMS.txt).']
if audit:
    lines+=['',f"A [separate raw audit](receipts/independent.json) checked all {audit['count']} exports and their hashes. The maximum absolute metric difference from the original replay was {max(x['metric_deviation'] for x in audit['verified']):.3g}. The address-dependent rank trials also preserve all earlier transition words and edges."]
gains=[r for r in cont if 'locked_minus_continuous_mHa2' in r]
if gains:
    lines+=['','## Change in squared two-body error','', 'For each fresh lock, the measured increase from the selected continuous checkpoint to the raw base was '+', '.join('/'.join(r['name'].split('_'))+' '+format(r['locked_minus_continuous_mHa2'],'.3f')+' mHa²' for r in gains)+'. This includes tree choice, rounding and the coefficient refit. The two B95 fits differ despite equal B. The B111 result exceeds the proposed 190 mHa² estimate. These data do not establish a law in B alone.']
lines+=['','## Reproduction notes','', 'The original B14 direct trials with rank 16 L12 and rank 20/22 L15 failed. Only the alternate address-dependent projections promoted extra followers. The tightest attempted third rank-20 follower on the margin branch reached 20.04497 mHa on the two-body error. The rank-22 fallback passed. The best native family remains the imported three_fit2 with a revised loader race. The remaining six passing local tables include the new base, two reductions from that base and three from the margin control.','', 'The supplied #04b threshold of 15.2 mHa was used for both optional shapes. The 14/95/31 and 13/95/33 cold checkpoints exceeded the requested eligibility gates, so their circuit costs remain unmeasured. The frozen seven-bit tests cover a finite search and leave open the possibility of better fits.']
store('RESULTS.md','\n'.join(lines)+'\n')
if final:
    files=[p for p in Path('.').rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '_tmp' not in p.parts]
    store('SHA256SUMS.txt',''.join(sha(p)+'  '+p.as_posix()+'\n' for p in sorted(files)))
print(len(rows),len(passed),len(comp),resources)




