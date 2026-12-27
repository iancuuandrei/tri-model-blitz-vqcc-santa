# SPDX-License-Identifier: Apache-2.0
"""Create deterministic source-only archive and a verification ledger."""
from pathlib import Path
import datetime,zipfile,hashlib,json,sys,os
root=Path(__file__).resolve().parent
def get(path):return json.loads((root/path).read_bytes())
def put(path,obj):(root/path).write_bytes((json.dumps(obj,indent=2)+'\n').encode())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def records():
    builds={};expected={}
    for name in ['final35','final34','final33','final32','early35','early34','early33']:
        folder=root/name
        info=get(folder/'build.json')
        kit=get(folder/'vqk.json')
        pin=get(folder/'liveness.json')
        files={f:sha(folder/f) for f in ['parent.kmx','invsqrt.kmx','invsqrt.kmb']}
        assert kit['status']=='PASS' and kit['verified_shots']==3133452 and kit['failed_shots']==0
        assert kit['run']['threads']==2 and kit['circuit_sha256']==info['kmb_sha256']==files['invsqrt.kmb']
        assert kit['num_qubits']==info['peak']==pin['allocated']==int(name[-2:])
        assert pin['sha256']==info['kmx_sha256']==files['invsqrt.kmx']
        assert info['raw_sha256']==files['parent.kmx']
        expected[name]=files
        charge=kit['toffoli_equivalent']-kit['toffoli_count']
        width=info['peak']
        row=dict(width=width,expected_source_Toffoli=info['estimate'],vqk_Toffoli=kit['toffoli_count'],
                 direct_T=kit['t_count'],rotations=kit['rotation_count'],rotation_and_T_charge=charge,
                 minimum_margin=kit['min_margin_units'],score=kit['score'],shots=kit['verified_shots'],
                 status=kit['status'],interval_bound=pin['minimum_pinned_width'],sha256=kit['circuit_sha256'],
                 seconds=kit['run']['seconds'],exp_Toffoli_limit_for_53000=53000/width-charge,
                 exp_Toffoli_limit_for_58597=58597/width-charge)
        if name.startswith('final'):
            plan=get(f'analysis/plan{width}.json')
            assert plan['status']=='OPTIMAL' and plan['expected_backend']==plan['lower_bound_in_model']
            assert plan['plan']==info['schedule']
            row['prior_stages']=sum(a+b for tag,_,_,a,b in info['stages'] if not (tag.startswith('BM') or tag=='END'))
            row['optimized_backend']=plan['expected_backend']
            assert row['prior_stages']+row['optimized_backend']==info['estimate']
            row['edges']=len(plan['graph'])
        else:
            row['scratch_after_stream']=info['endpoint']['free_after']
            row['stream_charge']=info['endpoint']['charge']
        if (folder/'alloutcome.json').exists() and (folder/'alloutcome.json').stat().st_size:
            ao=get(folder/'alloutcome.json')
            assert ao['n_rows']==3133452 and ao['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES'
            assert ao['child']==files['invsqrt.kmx'][:12] and ao['parent']==files['parent.kmx'][:12]
            assert not ao['targets_skipped'] and not ao['uncovered_targets']
            row['qhdl']=ao['verdict']
        if (folder/'measurement_proof.json').exists():
            proof=get(folder/'measurement_proof.json')
            assert proof['kmx_sha256']==info['kmx_sha256'] and proof['domain']==3133452
            row['proof']=proof['result']
        builds[name]=row
        print(name,row['score'],row['expected_source_Toffoli'],row['vqk_Toffoli'],flush=True)
    put('results.json',dict(best=min(builds,key=lambda k:builds[k]['score']),builds=builds))
    put('expected.json',expected)
    return list(builds)

def source():
    inputs=[f for f in root.iterdir() if f.is_file() and (f.suffix in ('.py','.sh','.md') or
            f.name in ['NOTICE','LICENSE','requirements.txt','expected.json'])]
    for name in ['vendor','LICENSES','analysis']:
        inputs.extend(f for f in (root/name).rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    return inputs

def archive(name,inputs):
    z=root/name
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as f:
        for path in sorted(inputs):
            target=path.relative_to(root).as_posix()
            hdr=zipfile.ZipInfo(target,(2026,12,26,0,0,0))
            hdr.create_system=3
            hdr.external_attr=(0o100755 if path.suffix=='.sh' else 0o100644)<<16
            f.writestr(hdr,path.read_bytes(),zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None
        if name=='source.zip':
            assert not any(path.endswith(('.kmb','.kmx','.npz','.pyc')) for path in f.namelist())
            assert all(p in f.namelist() for p in ('optimizer.py','liveness.py','carry.py','functions.py','encode.py','release.py','LICENSE','NOTICE','README.md'))
    print(name,len(inputs),z.stat().st_size,sha(z))
    (root/(name+'.sha256')).write_bytes((sha(z)+'  '+name+'\n').encode())

if __name__=='__main__':
    names=records()
    archive('source.zip',source())
    if '--source-only' in sys.argv:sys.exit(0)
    proofs=[root/'source.zip',root/'source.zip.sha256',root/'results.json']
    for n in names:
        proofs.extend(f for f in (root/n).iterdir() if f.is_file() and f.suffix in ['.json','.kmb','.kmx'])
    if (root/'rebuild.json').exists():proofs.append(root/'rebuild.json')
    if (root/'tmp/units.json').exists():proofs.append(root/'tmp/units.json')
    archive('evidence.zip',proofs)

