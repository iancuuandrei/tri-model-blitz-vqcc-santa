# SPDX-License-Identifier: Apache-2.0
"""Package the independently verified local build. Never sends anything."""
from pathlib import Path
import hashlib,sys,os,json,shutil,zipfile,statistics,math
from freeze import sha,pack,write
R=Path(__file__).resolve().parents[1]
S=R/'src'; O=S/'output'; A=O/'official'; L=R/'logs'
OUT=R/'out'
def load(p):return json.loads(p.read_bytes())
def put(p,d):write(p,json.dumps(d,indent=2)+'\n')
def evidence_checks():
    prj=R.parents[1]
    ver=prj/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py'
    module=prj/'data/official/kickmix/kickmix.so'
    kit=prj.parent/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'
    vh=sha(ver);mh=sha(module)
    assert vh=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
    assert mh=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    kmb=sha(O/'invsqrt.kmb');kmx=sha(O/'invsqrt.kmx')
    assert load(O/'build.json')['kmb_sha256']==kmb
    assert load(O/'build.json')['kmx_sha256']==kmx
    assert sha(O/'parent.kmx')==load(O/'build.json')['raw_sha256']
    stages=load(O/'stages.json')
    assert stages['kmb_sha256']==kmb and sum(a['expected'] for a in stages['stages'])==1510
    v=load(O/'vqk.json')
    assert v['status']=='PASS' and v['score']<62965.17 and v['num_qubits']==36
    assert v['verified_shots']==3133452 and v['failed_shots']==0 and v['circuit_sha256']==kmb
    a=load(O/'alloutcome.json')
    assert a['parent']==sha(O/'parent.kmx')[:12] and a['child']==kmx[:12]
    assert a['n_rows']==3133452 and a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
    assert a['tool_sha256']==sha(kit/'qhdl_alloutcome.py')
    start=1
    for b in a['batches']:
        assert b['first_x']==start and b['last_x']==start+b['n_rows']-1
        assert b['targets_skipped']==0 and b['uncovered_targets']==[]
        assert all(r['equivalent'] and not r['phase_differs'] and not r['state_differs'] for r in b['runs'])
        start+=b['n_rows']
    assert start==3133453
    for f in ('measurement_proof','domain','affine_proof'):
        data=load(O/(f+'.json'))
        assert data['kmx_sha256']==kmx and data.get('rows',data.get('domain'))==3133452
    p=load(O/'measurement_proof.json');d=load(O/'domain.json')
    assert p['measurements']==1272 and p['residual_signs']==0
    assert d['mask_mismatches']==d['phase_mismatches']==d['carry_mismatches']==0
    assert all(r['input_restored'] and r['scratch_clean'] for r in (p,d))
    assert d['margin']==71998893 and d['qubits']==36 and d['observables']==33
    ac=load(O/'cost_proof.json')
    assert ac['kmx_sha256']==kmx and ac['kmb_sha256']==kmb and ac['expected']==1510
    archive=R/'source.zip'
    redone=load(L/'win_clean_rebuild.json')
    assert redone['source_sha256']==sha(archive) and redone['isolated']
    assert (L/'linux_replay.txt').read_text(encoding='utf-8-sig').strip().endswith('PASS')
    with zipfile.ZipFile(archive) as z:
        assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
        assert {'NOTICE','LICENSE','MANIFEST.sha256','expected.sha256'}<=set(z.namelist())
        for n in z.namelist():
            assert z.read(n)==(S/n).read_bytes()
            assert not n.endswith(('.kmb','.kmx','.json','.pkl','.npy','.so','.dll','.pyc'))
            if n.endswith(('.py','.sh','.cpp','.ps1')):assert b'SPDX-License-Identifier: Apache-2.0' in z.read(n)[:300]
        for line in z.read('MANIFEST.sha256').decode().splitlines():
            h,n=line.split('  ',1);assert h==hashlib.sha256(z.read(n)).hexdigest()
    for name,obj in redone['products'].items():
        assert obj['sha256']==obj['rebuild_sha256']==sha(O/name)
        assert (O/name).read_bytes()==(R/'linux_clean/output'/name).read_bytes()==(R/'win_clean/output'/name).read_bytes()
    receipt=dict(source_sha256=sha(archive),kmb_sha256=kmb,kmx_sha256=kmx,official_sha256=vh,
                 kickmix_sha256=mh,qhdl_bitsim_sha256=sha(kit/'qhdl_bitsim.py'),
                 qhdl_alloutcome_sha256=a['tool_sha256'],source_files=redone['files'],
                 windows_linux_rebuild_match=True,all_x=3133452,all_outcome_proof=p['result'],
                 vqk_score=v['score'],rejected_lane_cuts=sum(i['rejected'] for i in load(L/'lane_test.json')),
                 rejected_dividend_codes=sum(i['rejected'] for i in load(L/'park.json')))
    assert receipt['rejected_lane_cuts']==24 and receipt['rejected_dividend_codes']==6
    c=load(L/'constraints.json')
    assert c['inputs']==3133452 and c['signs']['21']['reachable_keys']==191
    assert c['signs']['21']['min_projection_conflicts']==10
    assert c['norm']['control_rank_including_binary']==8
    put(L/'release_audit.json',receipt)
    return receipt
def package():
    info=evidence_checks()
    kmb=info['kmb_sha256'];kmx=info['kmx_sha256']
    records=[];rows=[]
    for i,salt in enumerate(['','wave10-q36-A','wave10-q36-B']):
        r=load(A/f'verify_{i}.json');m=load(A/f'command_{i}.json')
        assert r['status']=='PASS' and r['verified_shots']==200540928 and r['score']<62965.17
        assert r['circuit_sha256']==m['circuit_sha256']==kmb and r['num_qubits']==36 and r['rotation_count']==33
        assert m['salt']==salt and m['returncode']==0 and len(m['cpus'])==2
        assert m['verifier_sha256']==info['official_sha256'] and m['engine_sha256']==info['kickmix_sha256']
        cmd=m['cmd']
        assert cmd[0]=='/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python'
        assert cmd[2].endswith('/data/official/verifiers/invsqrt/verify_submission_invsqrt.py')
        assert cmd[3].endswith('/src/output/invsqrt.kmb')
        assert cmd[4:]==['--n-p','10','--shots-per-x','64','--max-workers','2','--batch-size','5376','--salt',salt]
        assert m['address_limit_mib']==960 and m['peak_rss_kib']<960*1024
        assert 'Exit status: 0' in (A/f'usage_{i}.txt').read_text()
        assert abs(r['score']-36*(r['toffoli_count']+1+234.49139089535612))<1e-8
        records.append(dict(salt=salt,**r))
        rows.append(f"| {salt or 'Empty'} | {r['verified_shots']:,} | {r['toffoli_count']:.9f} | {r['score']:,.9f} | {m['peak_rss_kib']:,} |")
    mean=statistics.mean(r['score'] for r in records)
    worst=max(r['score'] for r in records)
    summary=load(A/'summary.json')
    assert all(r['num_ops']==22145 and r['max_toffoli_count']==1602 and
               r['t_count']==4 and r['worst_x']==183 for r in records)
    assert summary['complete'] and summary['results']==records and summary['total_shots']==601622784
    assert summary['score_mean']==mean and summary['score_max']==worst and summary['beats_62965_17']
    report=f"""# Local certification

**All three official salts passed.** The mean score was **{mean:,.9f}** and the worst was **{worst:,.9f}**. The mean is {62965.17-mean:,.6f} points below the supplied 62,965.17 record and {63258.481462926-mean:,.6f} below #34's three-salt mean. The worst run also cleared the first target by {62965.17-worst:,.6f} points. The run did not reach 60,000 or the supplied V30 target of 58,597.44.

| Salt | Shots | Mean Toffolis | Official score | Peak process RSS, KiB |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

The unmodified Google verifier ran locally in WSL using the project's Python environment. Each serial invocation used two workers, a two-CPU affinity mask, 64 shots per input, a batch size of 5,376 and a 960 MiB address-space cap per process. All 601,622,784 shots used the same KMB. The RSS column is the per-run maximum reported by GNU time. No network submission was made.

The edge-case receipt records x = 1, 2 and 3 at scale 10, with positive margins of 341,271,059,045, 292,743,830,742 and 217,852,073,026 fixed-point units. The sample simulator's sign column includes the intentional high wrap phase. The independent all-outcome proof isolates measurement signs and finds zero residuals.

The evidence archive contains the full verifier outputs, commands, timestamps, engine hashes, memory receipts, local checks and independent build logs. Rebuilds on Windows and WSL matched all four generated artifacts byte for byte. The Apache-2.0 source contains no binary circuits, downloaded lookup tables or stored angle arrays.

## Additional checks on the two constrained stages

The fourth MAIN carry wire would require a cheaper way to retire a second sign. Across the exact domain there are 191 combinations of the seven divisor digits and w20. They determine w21 uniquely. The broader prefix-bin model includes 192 combinations. Testing every nonzero linear direction on the reachable keys showed that dropping even the best direction creates ten conflicting pairs. For example, inputs 1,082,128 and 1,115,135 have opposite w21 with keys 2 and 3. No polynomial through degree four fits the full set over GF(2). Degree five is feasible. This rules out a linear reduction to seven inputs for that choice of signals. It does not bound the best reversible implementation of a nonlinear decoder.

For NORM I also allowed arbitrary switch controls when both positions of the existing 11-position network carry structural zeros. A rank search still required eight joint coordinates including the four binary scale controls. Keeping 34 reverse swaps and materializing these controls already costs at least 38 before phase repairs in this model. The supplied V30 reverse estimate of 37.78125 needs a change to that model.

## File identities

| Artifact | SHA-256 |
|---|---|
| KMB | `{kmb}` |
| KMX | `{kmx}` |
| Source archive | `{info['source_sha256']}` |
| Google verifier | `{info['official_sha256']}` |
| Kickmix | `{info['kickmix_sha256']}` |

"""
    write(R/'METHOD.md',report+(S/'METHOD.md').read_text(encoding='utf-8'))
    OUT.mkdir(exist_ok=True)
    for p in O.rglob('*'):
        if p.is_file():
            q=OUT/p.relative_to(O);q.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,q);assert sha(p)==sha(q)
    for f in ['LICENSE','NOTICE']:shutil.copyfile(S/f,R/f)
    files={'out/'+p.relative_to(O).as_posix():p for p in O.rglob('*') if p.is_file() and p.suffix not in ('.kmx','.kmb')}
    for name in ['release_audit.json','win_clean_rebuild.json','linux_replay.txt','prefix_comparison.json','affine.txt',
                 'audit_cost.txt','logic.txt','synthesis.txt','lp.txt','signs.txt','check.txt','domain.txt','official.log',
                 'lane_test.json','park.json','constraints.json','edges.json','banks.json','pebble.json','external_hashes.txt','tool_versions.txt']:
        files['logs/'+name]=L/name
    for name in ['lane_test.py','park.py','edges.py','constraints.py','lp_negative.py','banks.py','pebble.py','compare.py','freeze.py','linux_replay.sh','release.py']:
        files['research/'+name]=R/'research'/name
    for name in ['METHOD.md','LICENSE','NOTICE']:files[name]=R/name
    pack('evidence.zip',files)
    with zipfile.ZipFile(R/'evidence.zip') as z:
        assert not z.testzip()
        assert all(z.read(n)==p.read_bytes() for n,p in files.items())
    paths=[R/f for f in ['source.zip','evidence.zip','METHOD.md','LICENSE','NOTICE']]+sorted(p for p in OUT.rglob('*') if p.is_file())
    write(R/'SHA256SUMS.txt',''.join(f'{sha(p)}  {p.relative_to(R).as_posix()}\n' for p in paths))
    print(report)
    print('Evidence archive',sha(R/'evidence.zip'),len(files))
if __name__=='__main__':
    if 'local' in sys.argv:print(evidence_checks())
    else:package()

