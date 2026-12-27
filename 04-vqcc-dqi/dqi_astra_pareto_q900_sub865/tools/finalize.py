# SPDX-License-Identifier: Apache-2.0
"""Audit immutable receipts against actual artifacts and assemble the final evidence."""
from pathlib import Path
import json, csv, hashlib, shutil, zipfile, re, io
import statistics
w=Path(__file__).resolve().parents[1]
src=w/'src';e=w/'evidence';rel=w/'release'
def js(p):return json.loads(Path(p).read_bytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvfile(p,r):
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=r[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(r)
    mkfile(p,f.getvalue())
def mkfile(path,body):
    b=(body.rstrip()+'\n').encode('utf-8')
    if not path.exists():
        with path.open('xb') as f:f.write(b)
    assert path.read_bytes()==b,path
def copy(p,q):
    if not q.exists():
        with p.open('rb') as a,q.open('xb') as b:shutil.copyfileobj(a,b,1<<20)
    assert sha(p)==sha(q)
def main():
    key=js(src/'stack/lowering.json')
    ref=src/key['selected'];meta=js(ref.with_suffix('.resources.json'))
    parent=js(e/'parent.json')
    new=js(e/'prescreen.json')
    portal=js(e/'portable-rebuild.json')
    identity=js(e/'rebuild.json')
    h=key['sha256']
    assert sha(ref)==meta['sha256']==new['circuit_sha256']==portal['sha256']==identity['sha256']==h
    assert sha(rel/'source.zip')==portal['archive'] and portal['byte_equal'] and identity['byte_equal']
    assert new['shots']>=30000 and not (new['value_errors']+new['phase_errors'])
    rc=js(e/'official.json');assert rc['sha256']==h and rc['shots']==307200 and len(rc['salts'])==3
    salts=['','fusion-proof-A','fusion-proof-B']
    vhash=sha(w.parents[1]/'data/official/verifiers/dqi/verify_submission_dqi.py')
    libhash=sha(w.parents[1]/'data/official/kickmix/kickmix.so')
    assert vhash=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert libhash=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    official=[]
    for i,info in enumerate(rc['salts']):
        f=e/info['file'];assert sha(f)==info['sha256']
        s=js(f)
        assert s['circuit_sha256']==h and info['salt']==salts[i]
        assert s['verified_shots']==102400 and s['num_qubits']==889 and s['max_toffoli_count']==329309
        assert s['num_ops']==meta['ops']==69385462
        assert s['m']==4095 and s['n']==70 and s['degree']==12
        q=s['num_qubits'];T=s['toffoli_count']; score=s['score'];R=s['repetition_factor']
        assert abs(R*q*q*T-score)<.001
        assert T==sum(s['shot_operation_counts'][k] for k in ('CCX','CCZ','CSWAP'))/102400
        text=(e/f'official-{i}.log').read_text(encoding='utf-8',errors='replace')
        peak=re.search(r'memory\.peak=(\d+)',text)
        swap=re.search(r'swap\.peak=(\d+)',text)
        assert peak and int(peak[1])<=2304*1048576,(i,peak)
        assert re.search(r'oom_kill 0\b',text)
        official.append(dict(salt=info['salt'] or 'default',Q=q,T_mean=T,R=R,score=score,shots=s['verified_shots'],
                            value_errors=s['value_errors'],phase_errors=s['phase_errors'],status=s['status'],
                            workers=2,peak_RAM_bytes=int(peak[1]),peak_swap_bytes=int(swap[1]) if swap else '',
                            receipt_sha256=info['sha256'],kmb_sha256=h,verifier_sha256=vhash,kickmix_sha256=libhash))
    total_v=sum(t['value_errors'] for t in official);total_p=sum(t['phase_errors'] for t in official)
    mean=statistics.mean(r['score'] for r in official)
    mt=statistics.mean(r['T_mean'] for r in official)
    assert abs(rc['score']-mean)<0.001
    paired=rows(e/'paired_widths.csv');assert len(paired)==13
    common=js(e/'paired.json')['inputs_sha256']
    for row in paired:
        rec=js(e/(('paired' if row['policy']=='integrated' else Path(row['file']).stem)+'.json'))
        assert rec['circuit_sha256']==row['sha256'] and rec['inputs_sha256']==common
        assert rec['shots']==int(row['shots'])==2048 and rec['num_qubits']==int(row['Q'])
        assert rec['mean_toffoli']==float(row['T_mean']) and rec['static_toffoli']==int(row['static_T'])
        assert abs(float(row['score_projection']) - (1.1912604648115832 * int(row['Q'])**2) * float(row['T_mean']))<.001
        assert not rec['value_errors'] and not rec['phase_errors']
        assert row['sha256']==sha(w/row['file'])
        assert not int(row['phase_errors']) and not int(row['value_errors'])
    assert min(paired,key=lambda row:float(row['score_projection']))['sha256']==h
    source_rows=rows(e/'stage_comparison_3draws.csv')
    same=rows(e/'stages.csv')
    assert source_rows[-1]['stage']=='total' and len(source_rows)==len(same)+1
    assert abs(float(source_rows[-1]['new_mean'])-mt)<1e-8
    assert abs(float(source_rows[-1]['old_mean'])-parent['mean_T'])<1e-8
    stages=[]
    for a,b in zip(same,source_rows[:-1],strict=True):
        assert a['stage']==b['stage']
        stages.append(dict(stage=a['stage'],old_static=a['old_static'],new_static=a['new_static'],static_change=a['delta_static'],
                  paired_2048_change=a['delta_mean'],archived_engine_307200_mean=b['old_mean'],official_307200_mean=b['new_mean'],
                  three_draw_change=b['delta_mean'],gate_shot_change=b['delta_gate_shots']))
    assert sum(float(r['old_mean']) for r in same)-float(next(r for r in paired if r['Q']=='900')['T_mean'])==2264.81787109375
    assert sum(int(s['static_change']) for s in stages)==-1256
    sd=sum(float(s['paired_2048_change']) for s in stages)
    assert abs(sd+1267.19580078125)<1e-9
    stages.append(dict(stage='total',old_static=330565,new_static=329309,static_change=-1256,paired_2048_change=sd,
                       archived_engine_307200_mean=parent['mean_T'],official_307200_mean=mt,three_draw_change=source_rows[-1]['delta_mean'],
                       gate_shot_change=source_rows[-1]['delta_gate_shots']))
    copy(ref,rel/'dqi.kmb')
    copy(rel/'offline/LICENSE',rel/'LICENSE');copy(rel/'offline/NOTICE',rel/'NOTICE')
    for idx in range(3):copy(e/f'official-{idx}.json',rel/f'official-{idx}.json')
    copy(w/'widths.html',rel/'widths.html')
    for tbl in ('remaining.csv','wide_stage_deltas.csv'):copy(e/tbl,rel/tbl)
    gaps=rows(e/'remaining.csv')
    assert len(gaps)==13 and len(rows(e/'wide_stage_deltas.csv'))==169
    assert [int(r['constant_saving_to_beat_300B']) for r in gaps if r['Q'] in ('889','900','912')]==[9864,16608,23953]
    csvfile(rel/'official.csv',official)
    csvfile(rel/'stages.csv',stages)
    csvfile(rel/'pareto.csv',paired)
    summary=dict(sha256=h,Q=meta['Q'],static_T=meta['static_T'],num_ops=meta['ops'],T_mean=mt,score_mean=mean,
                  change_vs_baseline=mean-parent['mean_cost'],shots=307200,value_errors=total_v,phase_errors=total_p,
                  zero_error_requirement_met=(total_v+total_p==0),beats_supplied_baseline=mean<parent['mean_cost'],
                  under_304_332_billion=mean<304332000000,under_300_billion=mean<300000000000,
                  under_288_billion=mean<288000000000,draws=official,portable_rebuild=portal,
                  notes='Mean of three separate full-draw scores. The reference is the archived Neon V2 engine mean. No upload.')
    mkfile(rel/'results.json',json.dumps(summary,indent=2))
    report=['# DQI width study and final verification','',
        f"The lowest native screening score came from the integrated 889-qubit build. Its three Google draws averaged **{mean/1e9:.9f} billion** with **{mt:,.9f} Toffolis per shot**. The baseline was {parent['mean_cost']/1e9:.9f} billion. The score change was {(mean-parent['mean_cost'])/1e9:+.9f} billion.",
        '',f"The three receipts contain {total_v} value or scratch errors and {total_p} phase-only errors in 307,200 shots. The strict zero-error requirement {'was met' if total_v+total_p==0 else 'was missed'}. The 304.332, 300 and 288 billion targets remain open. No leaderboard submission was made.",
        '', '## Google verifier','',
        '| Draw | Shots | Value | Phase | T per shot | Score, billions | Peak RAM, MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a in official:
        report.append(f"| {a['salt']} | {a['shots']:,} | {a['value_errors']} | {a['phase_errors']} | {a['T_mean']:,.9f} | {a['score']/1e9:.9f} | {a['peak_RAM_bytes']/2**20:.1f} |")
    report+=['', 'Each score uses the draw’s own error bound. We report the mean of three independent 102,400-shot scores. The native prescreen of the first 30,720 default-salt inputs overlaps the first draw. It is not extra evidence of 30,720 independent inputs. The archived reference is a Rust engine run. Its score is compared with the new Google verification using each circuit’s own input seed.',
        '', 'The Windows prescreen used 30,720 shots with zero observed errors. Its 328,510.9383789062 mean projected to 309.285874400 billion. The WSL launcher used two workers, one salt at a time, and a hard limit of 2,304 MiB of RAM. Large C++ allocations were backed by temporary files on D. The Google verifier and extension were checked by SHA-256. The evidence includes the raw JSON receipts and resource logs. The first launch encountered a WSL startup error. The first memory-limited attempt ran out of memory before completion. Both logs are retained. The successful runs used file-backed storage for allocations of at least 384 MiB.',
        '', '## Width comparison','',
        'Each row below used the same 2,048 controls and had zero observed errors. The last column prices the measured mean with the standard zero-error multiplier for 102,400 shots. Only the selected circuit received official verification.',
        '', '| Q | Recovery schedule | Static T | Native T per shot | Projected billions |',
        '|---:|---|---:|---:|---:|']
    labels={'integrated':'Integrated control','c6':'6-bit norm','c6f':'6-bit norm with fresh inverse','c6w':'6-bit norm and 3-bit child',
            'n11':'11 norm coordinates','n12':'12-bit norm','n18':'Norm and reciprocal child','n24':'Two norm levels and reciprocal child',
            'n27':'Full norm chain','keep23':'23-bit head across scan','keep24':'24-bit head across scan'}
    for t in paired:
        desc=labels[t['policy']]+(' and separate reciprocal scratch' if int(t['Q'])>=924 else '')
        report.append(f"| {t['Q']} | {desc} | {int(t['static_T']):,} | {float(t['T_mean']):,.9f} | {float(t['score_projection'])/1e9:.9f} |")
    report+=['','At 900 qubits, a tie with the supplied baseline required saving 8,011.98 charged gates per shot. The wider recovery and reciprocal replacements saved 1,000 static gates against the integrated control. On the common 2,048 inputs the new 900-qubit circuit saved 2,264.81787109375 charged gates per shot relative to the original 889-qubit baseline. At 925 qubits the circuit used the fewest Toffolis but paid the highest score. A full two-word checkpoint removes a single quotient recovery across the scan. Separate checkpoints at all 33 recoveries would need separate storage.',
        '','At 900 qubits, the 11-qubit expansion saved 997.6220703125 gates per shot relative to the integrated build. Return synthesis supplied 493.0830078125 of those savings. To beat 304.332 billion it still needed another 12,118 gates of constant savings per shot. The corresponding gap below 300 billion was 16,608 gates. At 912 qubits even replacing the return cost with the forward cost for all four stages, without accounting for any implementation overhead, projects to 305.772082172 billion.',
        '', 'The remaining.csv table gives signed gaps to equality and the smallest whole number of gates to save on every shot for a strict win. It holds the sampled means and full-draw zero-error multiplier fixed. The column for matching forward costs is a hypothetical calculation. The wide_stage_deltas.csv table contains the underlying 169 measured stage rows.',
        '','The eight polarized transforms and two border calls already save 1,476 gates against separate scalar products. Even granting free, exact reuse of every second-pass pure correction at those sites would save just 1,948 additional gates. The complete correction for one linear unit had quadratic rank 48 for each selected length under linear readout. Two simultaneous inversions cost 185 gates versus 118 separately with the tested field kernels.',
        '', '## Stage attribution','',
        'Negative changes are savings. The paired change uses identical inputs. The full-draw comparison uses the archived engine baseline and the new Google receipts, with the same salt names but different hash-derived inputs. The stage counter replays the classical conditions and assigns the residual to Chien only after checking the 10-to-1 CCX/CCZ structure and reconciling all charged instruction totals.',
        '', '| Stage | Static change | Paired change | Baseline mean | New mean | Three-draw change |',
        '|---|---:|---:|---:|---:|---:|']
    for t in stages:
        report.append(f"| {t['stage'].replace('_',' ')} | {int(t['static_change']):+d} | {float(t['paired_2048_change']):+.6f} | {float(t['archived_engine_307200_mean']):,.6f} | {float(t['official_307200_mean']):,.6f} | {float(t['three_draw_change']):+.6f} |")
    report+=['','## Carry-free tests','',
        'The dense Euclidean implementation and the independent Berlekamp–Massey locator passed 576 cases spanning all weights. The dense implementation needed 139 field words in its second division. A separate 70-word continued-fraction implementation passed 144 round trips including 34 degree-two quotients. The regular weight-35 forward schedule used 23,900 products and 35 inversions, or 1,005,865 gates at the stated kernel costs before reversal or scanning. Neither model is a compiled 865-qubit circuit. These costs apply to the tested schedules only.',
        '', '## Reproduction','',
        f"The selected file has {meta['ops']:,} operations and {portal['bytes']:,} bytes. The release was extracted to an empty directory and built with its own compiled Windows builder, without a prior circuit, a sibling project, or Google files. The new output matched every byte. See REBUILD.md in the archive. A separate build from the earlier source package also matched the same bytes. Its earlier archive hash is recorded for provenance.",
        '', 'Run `python -B check_release.py` from the release directory with Python 3.11 or newer. This offline consistency check reads the file manifests, both archives, the raw receipts, and the per-stage gate counts. It requires the complete release directory. It does not need the unpacked build folder or rerun Google verification.',
        '', f"**Circuit SHA-256** `{h}`", '', f"**Source SHA-256** `{portal['archive']}`",
        '', 'The source build includes the attributed v12 and m4 components, native builder sources, the narrow arithmetic integration and the additional width policies. The offline build uses PowerShell 7 on Windows, CPython 3.13, the Visual C++ 2022 toolchain, Windows SDK, setuptools, NumPy and pybind11 2.13.6. The verifier, competition library and its supporting environment are separate dependencies for official testing. Evidence and release checksums accompany the files.']
    mkfile(rel/'README.md','\n'.join(report))
    evidence={}
    for file in sorted(e.iterdir()):
        if not file.is_file() or file.suffix not in {'.csv','.json','.log','.sh'}:continue
        if file.name in {'package.log','micro.log','pareto.csv'}:continue
        evidence['receipts/'+file.name]=file
    for sub in ['stack/fusion_counts.json','stack/stages.json','stack/lowering.json','stack/local/merged.resources.json','stack/full.resources.json',
                'checkpoints/hold.json','checkpoints/inverses.json','checkpoints/tests.json','checkpoints/bindings.json','verify_pending_draw.sh','verify_storage.sh','account.py']:
        evidence['generation/'+sub]=src/sub
    for file in (src/'checkpoints').glob('*.resources.json'):evidence['generation/checkpoints/'+file.name]=file
    for name in ['carryfree.py','compact.py','study.py','check_cache_rank.py','stage_receipts.py','gen_inputs.py',
                 'kmbsim.cpp','kmbsim_wide.cpp','verify_portable.py','disk_allocator.cc','qualify.py','confirm_draws.py','compare.py','summary.py','remaining.py','finalize.py']:
        evidence['diagnostics/'+name]=w/'tools'/name
    for name in ('LICENSE','NOTICE','README.md','results.json','pareto.csv','stages.csv','official.csv','widths.html','remaining.csv','wide_stage_deltas.csv'):
        evidence[name]=rel/name
    evidence['METHOD.md']=w/'METHOD.md'
    evidence['check_release.py']=rel/'check_release.py'
    inventory=''.join(f'{sha(p)}  {n}\n' for n,p in sorted(evidence.items()))
    if not (rel/'evidence.zip').exists():
        with zipfile.ZipFile(rel/'evidence.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name,path in sorted(evidence.items()):z.write(path,name)
            z.writestr('inventory.sha256',inventory)
    with zipfile.ZipFile(rel/'evidence.zip') as z:
        assert not z.testzip() and z.read('inventory.sha256')==inventory.encode()
        for name,p in evidence.items():assert hashlib.sha256(z.read(name)).hexdigest()==sha(p)
    listing=[p for p in sorted(rel.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt']
    mkfile(rel/'SHA256SUMS.txt',''.join(f'{sha(p)}  {p.name}\n' for p in listing))
    print(report[2]);print(report[4]);print((rel/'SHA256SUMS.txt').read_text())
if __name__=='__main__':main()

