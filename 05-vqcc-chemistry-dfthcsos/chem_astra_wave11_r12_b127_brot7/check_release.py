# SPDX-License-Identifier: Apache-2.0
"""Standard-library check of release structure, archive equivalence and local receipts."""
from pathlib import Path
from hashlib import sha256
import sys,zipfile,json,io
def h(buf):return sha256(buf).hexdigest()
def audit(root):
    root=Path(root)
    manifest={line[66:]:line[:64] for line in (root/'SHA256SUMS.txt').read_text().splitlines() if line}
    assert set(manifest)=={'best.zip','full32.zip','source.zip','evidence.zip','METHOD.md'}
    for n,d in manifest.items():assert h((root/n).read_bytes())==d,n
    with zipfile.ZipFile(root/'evidence.zip') as e:
        assert e.testzip() is None
        assert len(set(e.namelist()))==len(e.namelist())
        read=lambda f:json.loads(e.read(f))
        meta=read('audit.json');replay=read('replay/comparison.json')
        assert replay['identical']==45 and not replay['mismatches'] and replay['source_sha256']==manifest['source.zip']
        assert read('replay/built.json')==read('measurements/built.json')==replay['products']
        with zipfile.ZipFile(root/'source.zip') as s:
            assert s.testzip() is None
            assert len(s.namelist())==len(set(s.namelist()))==replay['source_entries']
            assert {k:h(s.read(k)) for k in s.namelist()}==replay['source_members']
            assert json.loads(s.read('expected.json'))==replay['products']
            assert {'LICENSE','NOTICE','README.md','src/build11.py','src/official.sha256'}<=set(s.namelist())
            assert not any(n.lower().endswith(('.npz','.npy','.pt','.bin','.exe','.dll','.kmb','spaces.json'))for n in s.namelist())
            for n in s.namelist():
                if n.endswith(('.py','.cc','.sh')):assert b'SPDX-License-Identifier: Apache-2.0' in s.read(n)[:256]
            pins={x.split()[1]:x.split()[0] for x in s.read('src/official.sha256').decode().splitlines()}
            assert pins==read('replay/before.json')['files']==read('replay/after.json')['files']
            assert pins['verifiers/dfthcsos/verify.py']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
        for key in ['best','full32']:
            name=key+'.zip'
            a=meta['certificates'][key]
            assert manifest[name]==a['archive_sha256']==replay['products'][name]
            with zipfile.ZipFile(root/name) as f:
                assert f.testzip() is None and len(f.namelist())==14
                members={k:h(f.read(k)) for k in f.namelist()}
                assert members==a['manifest']
                assert members=={k:replay['products'][key+'/'+k] for k in members}
            p=read('measurements/'+key+'.proof.json')
            raw=read('packets/'+key+'.packets.json')
            assert raw['archive_sha256']==manifest[name] and raw['factor_sha256']==members['submission.npz']==p['submission_npz_sha256']
            assert p['negative_rejections']==260 and p['width']==raw['totals']['max_width']<=128
            assert p['ccx_per_pass']==raw['totals']['ccx']==raw['totals']['hmr']
            assert raw['totals']['nonzero_phase_coefficients']==raw['totals']['mismatched_addresses']==0
            assert len(p['loaders'])==len(raw['loaders'])==13
            for i,(r,b) in enumerate(zip(p['loaders'],raw['loaders'])):
                assert members[f'angle_k_{i}.kmb']==r['sha256']==b['sha256']
                assert r['k']==i and r['addresses']==1727 and r['z_pow']==0
                assert r['workspace_clean'] and r['selection_restored'] and r['phase_coefficients_zero']
                assert b['forward'] and b['reverse'] and len(r['mutations_rejected'])==20
                if key=='full32':assert b['arbitrary_proved'] and r['arbitrary_word_bits']==42 and not r['word_controls']
                else:assert r['forward'] and r['reverse']
            d='receipts/'+key+'/'
            assert e.read(d+'official-before.log')==e.read(d+'official-after.log')
            assert e.read(d+'before.sha256')==e.read(d+'after.sha256')
            assert {line.split()[1]:line.split()[0]for line in e.read(d+'before.sha256').decode().splitlines()}==members
            seeds=set()
            for salt in ['','wave11-r12-A','wave11-r12-B']:
                stem=d+(salt or 'default')
                run=read(stem+'.run.json');t=read(stem+'.json');res=t['resources'];m=t['metrics']
                assert run['receipt_sha256']==h(e.read(stem+'.json')) and run['salt']==salt
                assert run['verify_sha256']==pins['verifiers/dfthcsos/verify.py']
                assert run['cores']==[0,1] and run['threads']==2 and 0<run['peak_rss_KiB']<run['address_limit_KiB']<=4194304
                assert t==a['official'] and t['status']=='PASS' and t['verified_shots']==64*1727
                assert max(m['error_1'],m['error_2'])<.020 and m['Lambda']>49 and m['E_gap']>3.914898 and m['gap_in_domain']
                assert res['angles_toffoli_per_pass']==p['ccx_per_pass'] and res['angles_qubits']==p['width']
                assert t['toffoli_count']==6517+2*p['ccx_per_pass'] and t['num_qubits']==412
                assert abs(t['score']-t['lambda_eff']*412*t['toffoli_count'])<1e-5
                seeds.add(run['derived_seed'])
            assert len(seeds)==3
            print(name,a['contract'],'3/3 PASS',p['ccx_per_pass'],t['score'],manifest[name])
        print('Rebuild',replay['identical'],'of 45 matches.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    audit(sys.argv[1])
