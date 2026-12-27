"""Collect verified receipts. A partial set of salts is never recorded as a certification."""
from pathlib import Path
import csv,hashlib,sys,json,zipfile,os,shlex
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
E=ROOT/'evidence'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def main():
    H=sha('invsqrt.kmb')
    raw=sha('d3.kmb')
    v=read(E/'invsqrt.kmb.vqk.json')
    proof=read('invsqrt.branches.json')
    receipt=read('rebuild_receipt.json')
    assert H==v['circuit_sha256']==proof['sha256']==receipt['rebuilt_sha256']==receipt['expected_sha256']
    assert v['status']=='PASS' and v['verified_shots']==3133452 and v['failed_shots']==0 and v['num_qubits']==36
    assert receipt['source_sha256']==sha('source.zip') and receipt['cmp_kmb'] and receipt['byte_identical']
    assert proof['phase_independent_of_all_outcomes'] and proof['x_and_scratch_restored'] and proof['inputs']==3133452
    path=E/'alloutcome.json'
    equiv=read(path) if path.exists() and path.stat().st_size else None
    if equiv:
        assert equiv['child']==H and equiv['parent']==raw and equiv['n_rows']==3133452 and not equiv['uncovered_targets']
        assert equiv['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
    entries=[]
    for p in sorted(Path('.').glob('*.json')):
        if not p.name.startswith(('choice_','F0_','F4_','F5_','refit_','tune_')):continue
        r=read(p)
        if p.name.startswith('refit_'):
            r=dict(r['spec'],mode='emitted integer correction')
        if 'F' not in r:continue
        mode=r.get('mode','CR Bit-7' if not r['F'] else 'two-zone DD')
        entries.append(dict(file=p.name,frontend='CR' if r['F']==0 else 'DD',F1=r['F'] or 5,F2=1,
            mode=mode,H=r['h'],rotations=r['n'],margin_units=r['margin'],rotation_equivalents=r['c_rot'],
            worst_margin_x=r['worst'],max_error_ratio=r['max_ratio'],wrap_codes=r.get('wrap',''),
            colliding_codes=r.get('coll',''),inputs=3133452))
    with (E/'full_domain_fits.csv').open('w',newline='',encoding='utf8') as f:
        d=csv.DictWriter(f,fieldnames=entries[0]);d.writeheader();d.writerows(entries)
    official=[]
    salts=(E/'salts.txt').read_text().split()
    assert len(salts)==len(set(salts))==3
    hashes=(E/'verifier_inputs.txt').read_text().splitlines()
    assert len(hashes)==2 and hashes[1].split()[0]==H
    verifier_sha,verifier_path=hashes[0].split(maxsplit=1)
    if sys.platform=='win32' and verifier_path.startswith('/mnt/d/'):
        verifier_path='D:/'+verifier_path[len('/mnt/d/'):]
    assert sha(verifier_path)==verifier_sha
    replay=read(E/'replay_checks.json')
    assert replay['source_sha256']==sha('source.zip') and replay['replay_matches_all'] and all(replay['checks'].values())
    for i,salt in enumerate(salts,1):
        p=E/f'official-{i}.json'
        if not p.exists() or not p.stat().st_size:continue
        z=read(p)
        assert z['status']=='PASS' and z['circuit_sha256']==H and z['verified_shots']==3133452*64
        assert abs(z['worst_error_over_tolerance']-v['worst_error_over_tolerance'])<1e-14
        lines=(E/f'official-{i}.resources').read_text().strip().splitlines()
        assert lines[0].startswith('Command being timed: ') and lines[-1].strip()=='Exit status: 0'
        command=shlex.split(lines[0].split(': ',1)[1].strip('"'))
        assert command[2]==hashes[0].split(maxsplit=1)[1]
        assert command[3:]==['invsqrt.kmb','--max-workers','2','--salt',salt]
        assert z['num_qubits']==36 and z['num_ops']==v['num_ops'] and z['rotation_count']==32
        official.append(dict(run=i,salt=salt,host='WSL Ubuntu',max_workers=2,**z))
    res=dict(kmb_sha256=H,source_sha256=sha('source.zip'),byte_identical_rebuild=True,official_completed=len(official),
        official_shots=sum(z['verified_shots'] for z in official),official_three_salts_passed=(len(official)==3),
        reached_score_target=v['score']<=55500,improved_supplied_comparison=v['score']<58597.44,
        official_verifier_sha256=verifier_sha,regenerated_programs_match=True,
        vqk=v,branches=proof,alloutcome=equiv,official=official)
    if '--final' in sys.argv:
        assert len(official)==3 and res['official_shots']==601622784 and equiv
        assert equiv['targets_skipped']==0 and equiv['parts']==8
        groups=[]
        for name in ('peak_memory.txt','peak_memory_retry.txt'):
            lines=(E/name).read_text().strip().splitlines()
            usage=dict((k,int(v)) for k,v in (line.split() for line in lines[1:]))
            assert 0<usage['memory.peak']<=usage['memory.max']<=3*1024**3
            groups.append({'scope':lines[0],**usage})
        res['memory_evidence']=groups
        scores=[z['score'] for z in official]
        res.update(score_min=min(scores),score_max=max(scores),score_mean=sum(scores)/len(scores),
                   reached_score_target=max(scores)<=55500,improved_supplied_comparison=max(scores)<58597.44)
    save('verification.json',res)
    names=['invsqrt.branches.json','d3.stages.json','d3.kmb','rebuild_receipt.json','verification.json','fixed_cost_audit.py','BUDGET.md','retry_last.sh','evidence/peak_memory_retry.txt','evidence/retry-3.log',
           'check_outcome_parts.py','verify_local.sh','rebuild_check.sh','collect_evidence.py']
    names += ['evidence/'+n for n in ('activation.log','alloutcome.json','qhdl-open.json','qhdl-peak.json',
          'fixed_cost.json','full_domain_fits.csv','invsqrt.kmb.vqk.json','d3.kmb.vqk.json','salts.txt','timing.txt',
          'verifier_inputs.txt','search_replay.log','census_d3_structural.json','phase_census.json',
          'net_replay_final.log','rebuild_trial_04.log','replay_checks.json','windows_retry.json')]
    names += [p.as_posix() for pattern in ('evidence/activation/part*.json','evidence/official-*.*','evidence/peak_memory.txt') for p in Path('.').glob(pattern)]
    names += [z['file'] for z in entries]
    with zipfile.ZipFile('evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(set(names)):
            if Path(name).is_file() and Path(name).stat().st_size:z.write(name)
    Path('SHA256SUMS').write_text(''.join(f'{sha(f)}  {f}\n' for f in ('invsqrt.kmb','METHOD.md','source.zip','rebuild_receipt.json','verification.json','evidence.zip')))
    print('KMB',H,'LP runs',len(entries),'official',len(official),'shots',res['official_shots'],'activation parts',equiv['parts'] if equiv else 0)
if __name__=='__main__':main()
