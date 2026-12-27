# SPDX-License-Identifier: Apache-2.0
"""Consolidate receipts. Refuse missing evidence, mixed builds or unverified draws."""
from pathlib import Path
import hashlib,json,statistics,zipfile,sys
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2)+'\n')
def main():
    report={}
    for width,sub in [(36,'output'),(35,'q35')]:
        p=ROOT/sub
        raw=read(p/'build.json')
        fast=read(p/'vqk.json')
        h=digest(p/'invsqrt.kmb')
        assert fast['status']=='PASS' and fast['verified_shots']==3133452 and fast['failed_shots']==0
        assert fast['circuit_sha256']==h and fast['num_qubits']==width and fast['run']['threads']==2
        assert fast['rotation_count']==33 and fast['min_margin_units']==48661761
        assert raw['kmx_sha256']==digest(p/'invsqrt.kmx')
        assert raw['raw_sha256']==digest(p/'parent.kmx')
        assert raw['estimate']==sum(s[-2]+s[-1] for s in raw['stages'])
        for name in ('invsqrt.kmx','parent.kmx','invsqrt.kmb'):
            assert (p/name).read_bytes()==(ROOT/'cold'/sub/name).read_bytes()
            assert (p/name).read_bytes()==(ROOT/'reproduction'/sub/name).read_bytes()
        report[sub]={'width':width,'cold_rebuild':'identical KMX, parent KMX, KMB','sha256':h,
                     'score_one_shot':fast['score'],'expected_toffoli':raw['estimate'],
                     'angles':fast['rotation_count'],'margin':fast['min_margin_units']}
    saved=read(ROOT/'reproduction'/'work'/'angles33.json')
    assert saved['angles']==read(ROOT/'src'/'angles.json')['angles']
    source=ROOT/'source.zip'
    with zipfile.ZipFile(source) as z:
        assert not z.testzip()
        assert not any(n.lower().endswith(('.kmx','.kmb','.exe','.npz','.bin','.pyc')) for n in z.namelist())
        for n in z.namelist():
            assert z.read(n)==(ROOT/n).read_bytes(),n
            rebuilt=(ROOT/'reproduction'/n).read_bytes()
            if n=='src/angles.json':
                # The calibration rewrites the JSON text with LF on Windows.
                # All fields must still match, as must the KMX and KMB bytes above.
                assert json.loads(z.read(n))==json.loads(rebuilt),n
            else:
                assert z.read(n)==rebuilt,n
        report['source']={'sha256':digest(source),'entries':len(z.namelist())}
    save(ROOT/'analysis'/'rebuild.json',report)
    if '--build-only' in sys.argv:
        print(report);return
    f=ROOT/'output'
    kmx=digest(f/'invsqrt.kmx')
    audit=read(f/'measurement_proof.json')
    assert sum(r['domain'] for r in audit)==3133452
    assert all(r['kmx_sha256']==kmx and r['measurements']==1740 and r['conditional_intervals']==166 for r in audit)
    evidence=read(f/'alloutcome.json')
    assert evidence['child']==kmx and evidence['parent']==digest(f/'parent.kmx')
    last=0
    for b in evidence['batches']:
        assert b['first']==last+1
        assert b['last']-last==b['result']['n_rows']
        assert not b['result']['targets_skipped'] and not b['result']['uncovered_targets']
        assert b['result']['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
        last=b['last']
    assert last==3133452
    folder=f/'official'
    draws=[]
    for name in ('atlas','quartz','birch'):
        cmd=(folder/(name+'.cmd')).read_text().split()
        salt=cmd[cmd.index('--salt')+1]
        assert salt=='inv-blitz-20261226-'+name
        assert cmd[cmd.index('--max-workers')+1]=='2'
        assert cmd[cmd.index('--shots-per-x')+1]=='64' and cmd[cmd.index('--n-p')+1]=='10'
        assert '--seed' not in cmd
        data=read(folder/(name+'.json'))
        assert data['status']=='PASS' and data['verified_shots']==200540928 and data['circuit_sha256']==report['output']['sha256']
        assert data['num_qubits']==36 and data['rotation_count']==33 and data['worst_error_over_tolerance']<1
        draws.append(dict(salt=salt,**data))
    scores=[r['score'] for r in draws]
    report['official']=dict(shots=sum(r['verified_shots'] for r in draws),mean=statistics.mean(scores),
         minimum=min(scores),maximum=max(scores),mean_toffoli=statistics.mean(r['toffoli_count'] for r in draws),
         worst_error_ratio=max(r['worst_error_over_tolerance'] for r in draws),
         below_58597_44=max(scores)<58597.44,below_54500=max(scores)<=54500,below_54000=max(scores)<=54000,draws=draws)
    report['qhdl']={'legal_inputs':last,'batches':len(evidence['batches']),'verdict':evidence['verdict']}
    report['branch_proof']=dict(domain=3133452,measurements=1740,conditional_intervals=166)
    q35=read(ROOT/'q35/alloutcome.json')
    q35proof=read(ROOT/'q35/measurement_proof.json')
    assert q35['child']==digest(ROOT/'q35/invsqrt.kmx') and q35['parent']==digest(ROOT/'q35/parent.kmx')
    assert q35['n_rows']==3133452 and all(r['result']['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not r['result']['uncovered_targets'] and not r['result']['targets_skipped'] for r in q35['batches'])
    assert all(r['kmx_sha256']==q35['child'] and r['measurements']==1402 and r['conditional_intervals']==84 for r in q35proof)
    assert sum(r['domain'] for r in q35proof)==3133452
    report['q35']['qhdl']=q35['verdict']
    report['q35']['branch_proof']=dict(domain=3133452,measurements=1402,conditional_intervals=84)
    report['isolated_32']=read(ROOT/'work/lane32.json')
    report['local_32_deletion_bound']=read(ROOT/'analysis/dual_encoded32.json')['upper_float']
    report['v30_input_reference']=read(ROOT/'analysis/public.json')
    report['v30_stages']=read(ROOT/'analysis/v30_stages.json')
    assert sum(r['expected'] for r in report['v30_stages'].values())==44437/32
    save(ROOT/'RESULTS.json',report);print(report['official'])
if __name__=='__main__':main()

