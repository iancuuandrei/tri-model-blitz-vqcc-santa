# SPDX-License-Identifier: Apache-2.0
"""Build a read-only release snapshot from the two measured build trees."""
import hashlib, json, math, statistics, os, sys, shutil, zipfile
from pathlib import Path
w=Path(__file__).resolve().parent
kit=Path('04-google-quantum-vqcc/sota_strike/dqi_astra_313b_to_sub295b')
a=w/'src'/kit
b=w/'repro'/kit
def sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def put(p,d):p.write_text(json.dumps(d,indent=2)+'\n',newline='\n')
def verify_repro():
    z=load(w/'source-audit.json')
    assert sha(w/'source.zip')==z['sha256']
    with zipfile.ZipFile(w/'source.zip') as f:
        for path,digest in z['file_hashes'].items():
            assert hashlib.sha256(f.read(path)).hexdigest()==digest==sha(w/'repro'/path),path
            if (w/'src'/path).exists():assert sha(w/'src'/path)==digest,path
    checks={}
    for rel in ['fusion/full.kmb','fusion/local/retained.kmb','fusion/local/merged.kmb','fusion/local/packed.kmb','dqi.kmb']:
        first,second=sha(a/rel),sha(b/rel)
        assert first==second
        checks[rel]=dict(primary=first,reproduced=second,bytes=(a/rel).stat().st_size)
    # Independent byte comparison of the final output, including header and tags.
    with open(a/'dqi.kmb','rb') as f,open(b/'dqi.kmb','rb') as g:
        while True:
            x=f.read(8<<20)
            y=g.read(8<<20)
            assert x==y
            if not x:break
    r=dict(source_sha256=z['sha256'],checked_source_inputs=len(z['file_hashes']),
           byte_identical=True,checkpoints=checks)
    put(w/'rebuild.json',r)
    return r
def expose():
    for name in ['LICENSE','NOTICE','dqi.resources.json']:
        shutil.copyfile(a/name,w/name)
    if not (w/'dqi.kmb').exists():os.link(a/'dqi.kmb',w/'dqi.kmb')
    assert os.path.samefile(a/'dqi.kmb',w/'dqi.kmb')
    assert sha(w/'dqi.kmb')==load(w/'dqi.resources.json')['sha256']
    print('candidate',load(w/'dqi.resources.json')['sha256'])
def finish():
    ledger=load(a/'dqi.resources.json')
    sig=sha(w/'dqi.kmb')
    assert sig==ledger['sha256']==load(w/'rebuild.json')['checkpoints']['dqi.kmb']['primary']
    cand=a/'receipts/candidate'
    ver=load(cand/'verifier-run-0-1-2.json')
    assert ver['circuit_sha256']==sig
    assert ver['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert ver['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    assert len(ver['draws'])==3
    salts=['','fourway-A','fourway-B','fourway-C','fourway-D']
    keys='verified_shots num_qubits circuit_sha256 value_errors phase_errors toffoli_count score reaction_depth num_ops'.split()
    rows=[]
    for i,salt in enumerate(salts):
        r=load(cand/f'engine-{i}.json')
        assert r['salt']==salt and r['circuit_sha256']==sig and r['verified_shots']==102400
        assert r['num_qubits']==ledger['Q'] and r['log2_delta']==-128
        if i<3:
            off=load(cand/f'official-{i}.json')
            assert ver['draws'][i]['salt']==salt
            for k in keys:assert off[k]==r[k],(i,k)
        rows.append(dict(salt=salt,official=i<3,failures=r['failures'],**{k:r[k] for k in keys+['status','repetition_factor']}))
    def agg(rs):
        return dict(shots=sum(r['verified_shots'] for r in rs),
            value_errors=sum(r['value_errors'] for r in rs),phase_errors=sum(r['phase_errors'] for r in rs),
            passed=all(r['status']=='PASS' for r in rs),
            mean_T=statistics.mean(r['toffoli_count'] for r in rs),
            mean_score=statistics.mean(r['score'] for r in rs))
    orig=agg(rows[:3])
    sweep=agg(rows)
    r0=1.1912604648115832
    unit=ledger['Q']**2*r0
    gap={str(t):math.floor(orig['mean_T']-t*1e9/unit)+1 for t in (304.51,298)}
    stage=load(a/'receipts/stages.json')
    assert stage['sha256']==sig
    by={r['stage']:r['executed_T'] for r in stage['stages']}
    conversion=by['converter']+by['converter_return']
    reg=load(a/'receipts/regression.json')
    assert reg['sha256']==sig
    rr={}
    for mode in ('ordinary','full_orbit','origin'):
        sel=[r for r in reg['panels'] if r['mode']==mode]
        assert len(sel)==8
        rr[mode]={k:sum(r[k] for r in sel) for k in ('shots','value_errors','phase_errors')}
        rr[mode]['bad_fixtures']=[r['fixture'] for r in sel if r['value_errors'] or r['phase_errors']]
    data=dict(circuit_sha256=sig,Q=ledger['Q'],static_T=ledger['static_T'],official=orig,engine=sweep,
              official_shots_also_in_engine=307200,
              zero_errors_official=not (orig['value_errors']+orig['phase_errors']),
              zero_errors_engine=not (sweep['value_errors']+sweep['phase_errors']),
              zero_error_cost_at_measured_T=orig['mean_T']*unit,
              required_integer_gate_savings_at_zero_errors=gap,scan_T_probe=by['chien'],
              conversion_T_probe=conversion,staged_probe_shots=stage['shots'],regression=rr,draws=rows)
    diagnosis=load(a/'receipts/trace_check.json')
    assert diagnosis['shot']==85663 and diagnosis['zero_locator'] and diagnosis['zero_numerator']
    assert load(a/'receipts/failure.json')['sha256']==sig
    data['residual_failure']={k:diagnosis[k] for k in ('shot','rotation','weight','events','zero_locator','zero_numerator','converter_restored','synthesis_restored','algebra')}
    put(w/'results.json',data)
    paths=['fusion/generator.log','fusion/input.json','fusion/fusion_counts.json','fusion/stages.json',
           'fusion/scan_fusion_calls.json','fusion/local/result.json','fusion/local/admission.json',
           'build.log','lowering.log','sweep.log','official.log','terminal.log','regress.log','failure.log','receipts/trace_check.json','receipts/failure.json','dqi.resources.json',
           'primitives/receipts.json','receipts/contracts.json','receipts/halves.json',
           'receipts/terminal.json','receipts/regression.json','receipts/stages.json']
    paths.extend(str(p.relative_to(a)) for p in cand.glob('*.json'))
    with zipfile.ZipFile(w/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for k in paths:z.write(a/k,Path(k).as_posix())
        for s in ['contracts.py','test_endpoint.py','test_arithmetic.py','failure.py','trace_check.py','heads.py','hoist6.py','singular.py','diagnostic.py']:
            z.write(a/s,'checks/'+s)
        for k in ['results.json','rebuild.json','source-audit.json','repro/rebuild.log','METHOD.md','README.md','NOTICE','LICENSE']:
            z.write(w/k,k)
    products=['README.md','source-audit.json','source.zip','evidence.zip','dqi.kmb','LICENSE','NOTICE','METHOD.md','results.json','dqi.resources.json','rebuild.json']
    (w/'SHA256SUMS').write_text(''.join(f'{sha(w/k)}  {k}\n' for k in products),newline='\n')
    print(json.dumps({k:v for k,v in data.items() if k!='draws'},indent=2))
if __name__=='__main__':
    for op in sys.argv[1:]:
        dict(expose=expose,compare=verify_repro,finish=finish)[op]()

