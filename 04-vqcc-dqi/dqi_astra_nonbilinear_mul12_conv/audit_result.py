# SPDX-License-Identifier: Apache-2.0
"""Build a status report directly from named circuit and test receipts."""
from pathlib import Path
import hashlib,csv,json,statistics,sys
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/n).read_text())
def main():
    before=read('basis/out.resources.json')
    after=read('dqi.resources.json')
    after2=read('recheck.resources.json')
    assert after['sha256']==after2['sha256']
    assert after['Q']==889 and after['static_T']==330475 and before['static_T']==330565
    assert [a['static_T']-b['static_T'] for a,b in zip(after['stages'],before['stages'])]==[0,0,0,0,0,0,-45,0,-45,0,0,0,0]
    salts=['','fusion-proof-A','fusion-proof-B']
    means=[]
    def record(path,identity):
        v=read(path)
        assert v['circuit_sha256']==identity
        assert v.get('verified_shots',v.get('shots'))==102400 and v['num_qubits']==889
        assert v['value_errors']==v['phase_errors']==0
        return v
    for label in ('dqi','recheck'):
        p=D/(label+'.kmb')
        # The source archive includes both resource ledgers but no compiled files.
        if p.exists():
            with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==after['sha256']
    native=official=0;rows=[]
    for i,salt in enumerate(salts):
        x=record(f'basis/engine-{i}.json',before['sha256'])
        y=record(f'receipts/engine-{i}.json',after['sha256'])
        assert x['salt']==salt==y['salt']
        if (D/f'receipts/full_native/kmbsim-{i}.json').exists():
            v=record(f'receipts/full_native/kmbsim-{i}.json',after['sha256'])
            assert v['salt']==salt
            native+=1
        passed=(D/f'receipts/official-{i}.json').exists()
        if passed:
            z=record(f'receipts/official-{i}.json',after['sha256'])
            for k in ('toffoli_count','score','max_toffoli_count','num_qubits','verified_shots','reaction_depth','num_ops'):
                assert z[k]==y[k],k
            with (D/f'receipts/official-{i}.json').open('rb') as f:
                assert read(f'receipts/stages-after-{i}.json')['receipt_sha']==hashlib.file_digest(f,'sha256').hexdigest()
            for op in ('CCX','CCZ','CSWAP'):
                assert z['shot_operation_counts'][op]==y['shot_operation_counts'][op]
            assert z['status']=='PASS'
            official+=1
        means.append([x['score'],y['score'],x['toffoli_count'],y['toffoli_count']])
        rows.append(f"| {i} | {salt or 'empty'} | {y['toffoli_count']:.9f} | {y['score']/1e9:.9f} | {'PASS' if passed else 'unconfirmed'} |")
    bs,ns,bt,nt=map(statistics.mean,zip(*means))
    scale=889**2*y['repetition_factor']
    assert abs(ns-scale*nt)<0.001
    table=list(csv.DictReader((D/'stage-delta.csv').open()))
    assert abs(sum(float(r['after_mean']) for r in table)-nt)<1e-8
    for target in [304332e6,300e9]:print('extra T required',nt-target/scale)
    total=official*102400
    if official==3:
        runs=[]
        for i,salt in enumerate(salts):
            folder=D/'receipts'
            meta_path=folder/f'verifier-run-{i}.json'
            if meta_path.exists():
                meta=read(meta_path)
                assert [x['salt'] for x in meta['draws']]==[salt] and meta['workers']==2
                assert meta['circuit_sha256']==after['sha256']
                assert meta['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
                assert meta['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
                rss=int(next(x.split()[-1] for x in (folder/f'official-{i}-rss.txt').read_text().splitlines() if 'Maximum resident set size' in x))
                assert rss<3*1024**2
                cap=folder/f'cgroup-{i}-peak-bytes.txt'
            else:
                # The original multi-draw invocation wrote the first untouched
                # Google result before WSL stopped. It did not yield a time report.
                assert i==0 and 'official0' in (folder/'draw0-process.log').read_text()
                rss=None;cap=folder/'cgroup-peak-bytes.txt'
            peak=int(cap.read_text())
            assert 0<peak<3*1024**3
            runs.append(dict(draw=i,salt=salt,worker_limit=2,peak_cgroup_bytes=peak,
                process_peak_kib=rss,receipt_sha256=hashlib.sha256((folder/f'official-{i}.json').read_bytes()).hexdigest()))
        (D/'receipts/official-index.json').write_text(json.dumps(dict(authority='Index of separate original Google receipts',draws=runs,circuit_sha256=after['sha256']),indent=2))
        stat=f'All three serial Google draws passed with two workers, zero value errors and zero phase errors in {total:,} shots. The highest recorded verification cgroup peak was {max(x["peak_cgroup_bytes"] for x in runs)/1024**3:.3f} GiB. Every official score and nonlinear gate count matches the corresponding native Rust result.'
        if runs[0]['process_peak_kib'] is None:
            stat+=' WSL stopped after writing draw 0. Its group peak survives, but its process timing report is unavailable. The remaining draws were run in separate capped sessions.'
    else:
        stat=f'Google verification covers {total:,} shots. {official} of 3 draws are complete. The three-draw result remains a native prescreen until the complete verifier receipts exist.'
        if (D/'receipts/ubuntu-interruption.txt').exists():
            stat+=' The Ubuntu instance stopped during verification. The existing official receipts are retained. The resume script skips only completed zero-error receipts for this digest.'
    newcv=sum(float(r['after_mean']) for r in table if r['stage'].startswith('converter'))
    oldcv=sum(float(r['before_mean']) for r in table if r['stage'].startswith('converter'))
    save=dict(sha256=after['sha256'],Q=889,T_static=330475,T_mean=nt,score_mean=ns,score_reference=bs,delta_native_mean=nt-bt,delta_static=-90,converter_reference=oldcv,converter_new=newcv,official_complete_draws=official,official_shots=total,engine_shots=307200,kmbsim_full_shots=native*102400,shortfall_to_304_332B_T=nt-304332e6/scale,shortfall_to_300B_T=nt-300e9/scale)
    save['authority']='Google verifier, three draws' if official==3 else 'Native Rust engine, three draws'
    save['converter_operation_rows']={key:len(list(csv.DictReader((D/f'charges{key}.csv').open()))) for key in (67,70)}
    save['official_value_errors']=sum(read(f'receipts/official-{i}.json')['value_errors'] for i in range(3) if (D/f'receipts/official-{i}.json').exists())
    save['official_phase_errors']=sum(read(f'receipts/official-{i}.json')['phase_errors'] for i in range(3) if (D/f'receipts/official-{i}.json').exists())
    (D/'result.json').write_text(json.dumps(save,indent=2))
    report=f"""# DQI benchmark II at 889 qubits

**The 304.332B and 300B targets remain unmet.** The paired border reduces the three-draw score from {bs/1e9:.9f}B to {ns/1e9:.9f}B. It saves 90 static Toffolis. All other static stage counts are unchanged. Nothing was uploaded.

The final dqi.kmb has {after['ops']:,} operations, 330,475 static Toffolis and {nt:,.6f} mean charged Toffolis. Its independently regenerated copy has the same SHA-256 digest, {after['sha256']}. The full original baseline also rebuilt with its expected digest, {before['sha256']}.

{stat}

The Windows Rust engine passed 307,200 shots with no value or phase errors. Native kmbsim additionally passed {native*102400:,} full-draw shots and a separate 256-shot smoke check per draw. These tests are separate uses of the same three input distributions and must not be added as independent statistical evidence. There is no claim of correctness for every syndrome of the inherited decoder.

| Draw | Salt | Mean T | Score in billions | Google |
|---:|---|---:|---:|---|
"""+'\n'.join(rows)+f"""

## What changed

The mixed CRT multiplier has 25 cross ANDs and 17 unary ANDs on each argument. For two scalars times 17 words its cost is 1,173 CCX with no auxiliary wire or phase cleanup. The previous kernel took 1,218 per traversal. Full normal forms prove the dirty-register circuit and adjoint on all 636 wires. Native long division checks all 16,777,216 field input pairs. The 42-AND standalone multiplier remains in use.

The two converter stages together now charge {newcv:,.6f} T, compared with {oldcv:,.6f} before. The converter target of 78,000 is still {newcv-78000:,.3f} away. At the observed zero-error factor, beating 304.332B requires a further reduction greater than {nt-304332e6/scale:,.3f} mean T and beating 300B requires more than {nt-300e9/scale:,.3f}.

| Stage | Before static | After static | Before mean | After mean | Change in mean |
|---|---:|---:|---:|---:|---:|
"""+'\n'.join(f"| {r['stage']} | {r['before_static']} | {r['after_static']} | {float(r['before_mean']):.6f} | {float(r['after_mean']):.6f} | {float(r['delta_mean']):+.6f} |" for r in table if int(r['before_static']))+"""

The small changes outside the border come from the circuit-hash-dependent sampling and HMR streams. The three baseline Rust receipts are used for matched stage accounting. Only the reference default Google receipt is required as a baseline cross-check.

## Evidence and bounds

* CONVERTER.md, charges70.csv, charges67.csv and stage-delta.csv give the mathematical operations and their physical gate counts on each draw. The raw entry trace is in stack/events.json or evidence/events.json in the source archive.
* PROOFS.md proves 17 ANDs are optimal for each of the two chosen unary maps in one nonlinear layer. General polarized rank lies between 22 and 25. The exact GF64 restriction and lift rule out rank 24 in both tested Frobenius families, including binary rank-two blocks with no GF4-linearity requirement.
* The 41-AND mixed, 41-AND depth-two, 24- and 22-term polarized, and 83-AND paired queries ended UNKNOWN under conflict budgets. No general exclusion follows. No new standalone 41-AND multiplier was found. All 23 completions in the two restricted orbit searches failed a separate check on the full multiplication tensor. The lift solver recovered all 514 planted positive controls.
* The first official attempt used an unnecessarily restrictive virtual-address limit and the next attempt reached the cgroup memory ceiling. Failed attempts carry no admission weight. The final bounded runner uses disk-backed allocator pages with the original verifier and Kickmix binaries.
* REBUILD-NATIVE.md documents the dependencies, clean build, native tests and official verification. The local source archive contains the implementation and proof scripts, with no compiled circuit as input.
"""
    (D/'README.md').write_text(report,encoding='utf-8')
    print(save)
if __name__=='__main__':main()
