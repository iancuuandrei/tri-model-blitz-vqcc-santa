# SPDX-License-Identifier: Apache-2.0
"""Validate receipt and member provenance and package the audit trail."""
from pack11 import *
import math,io,csv
W=Path('work');C=Path('clean');R=Path('release');L=Path('logs')
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def js(d):return (json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode()
def h(b):return hashlib.sha256(b).hexdigest()
salts=['','wave11-r12-A','wave11-r12-B']
names=['full32','best']
def orig():
    return dict(numerical_source_43='7ff64b0dfdbc8d482c3923191339b5cb76b1ae2736aa20a63b536768ebe397fa',
    compiler_source_37='f4e2e30498a3b6ccc468abe68b1281eb4ecee6a9d6670aa8cfbcc9e08aee8432',
    reference_source_28='c8b13e257d5f133aaf7480e50f85b08995649c389449142e5c3b33fa2f2a1ab3',
    compiler_source_42a='6f2b2525e0707ebf83321ad3f722bf011830e7e560190032e7f6faced508a33d',
    reference_source_42b='c278601df41b29ed152a12d8f23739edf49f03aaE1dee185dd63f5aca18c3dc1'.lower())
def summ(name):
    proof=read(W/(name+'.proof.json'));comp=read(W/(name+'.compile.json'))
    assert proof['width']<=128 and proof['negative_rejections']>=240
    rows=proof['loaders'];J=proof['J']
    assert len(rows)==len(comp['loaders'])==math.ceil(75/J)
    a=rows[0]['addresses']
    for k,row in enumerate(rows):
        assert row['k']==k and row['addresses']==a
        assert row['phase_coefficients_zero'] and row['workspace_clean'] and row['selection_restored']
        assert row['z_pow']==0 and row['qubits']<=128 and len(row['mutations_rejected'])==20
        assert row['ccx']==comp['loaders'][k]['ccx'] and row['sha256']==sha(W/name/f'angle_k_{k}.kmb')
        if proof.get('contract')=='sequential':assert row['forward'] and row['reverse']
        else:assert not row['word_controls'] and row['arbitrary_word_bits']==J*7
    assert comp['ccx']==proof['ccx_per_pass']==sum(r['ccx']for r in rows)
    manifest={f.name:sha(f)for f in (W/name).iterdir()}
    assert len(manifest)==len(rows)+1 and proof['submission_npz_sha256']==manifest['submission.npz']
    with zipfile.ZipFile(W/(name+'.zip')) as z:
        assert len(z.infolist())==len(manifest) and not z.testzip()
        assert {k:h(z.read(k))for k in z.namelist()}==manifest
    return dict(archive_sha256=sha(W/(name+'.zip')),manifest=manifest,contract=proof.get('contract','full XOR'),J=J,
        addresses=a,CCX_per_pass=comp['ccx'],max_width=proof['width'],HMR=sum(r['hmr']for r in rows),
        negative_rejections=proof['negative_rejections'],mixed_ranks=[r['rank']for r in comp['loaders']],
        pairs=sum(r['pairs']for r in comp['loaders']),high=sum(r['high']for r in comp['loaders']))
def receipts(name):
    a=summ(name);d=W/'receipts'/name
    if name in names:
        ar=R/(name+'.zip')
        assert sha(ar)==a['archive_sha256']
        pa=read(R/(name+'.packets.json'))
        assert pa['archive_sha256']==sha(ar) and pa['totals']['ccx']==a['CCX_per_pass']
        assert pa['totals']['nonzero_phase_coefficients']==pa['totals']['mismatched_addresses']==0
    assert (d/'official-before.log').read_bytes()==(d/'official-after.log').read_bytes()
    assert (d/'before.sha256').read_bytes()==(d/'after.sha256').read_bytes()
    assert {u.split()[1]:u.split()[0] for u in (d/'before.sha256').read_text().splitlines()}==a['manifest']
    runs=[];baseline=None
    for salt in salts:
        stem=salt or 'default';p=d/(stem+'.json')
        t=read(p);meta=read(d/(stem+'.run.json'))
        assert t['status']=='PASS' and t['verified_shots']==a['addresses']*64 and t['batch_size']==a['J']
        assert t['num_circuits']==math.ceil(75/a['J']) and t['brot']==7
        r=t['resources']
        assert r['angles_toffoli_per_pass']==a['CCX_per_pass'] and r['angles_qubits']==a['max_width']
        assert t['toffoli_count']==r['heuristic_toffoli']+2*r['angles_toffoli_per_pass']
        assert abs(t['score']-t['num_qubits']*t['lambda_eff']*t['toffoli_count'])<1e-5
        assert meta['threads']==2 and meta['cores']==[0,1] and meta['address_limit_KiB']==3145728
        assert meta['salt']==salt and 0<meta['peak_rss_KiB']<4194304
        assert meta['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
        assert meta['receipt_sha256']==sha(p)
        assert not (d/(stem+'.stderr')).read_bytes()
        if baseline is None:baseline=t
        assert baseline==t
        m=t['metrics'];assert max(m['error_1'],m['error_2'])<.020 and m['Lambda']>49 and m['E_gap']>3.914898 and m['gap_in_domain']
        runs.append(meta)
    assert len(set(m['derived_seed']for m in runs))==3
    return dict(**a,official=baseline,salts=runs)
def compare():
    with zipfile.ZipFile(R/'source.zip') as z:
        assert z.testzip() is None
        members={n:h(z.read(n)) for n in z.namelist()}
        for name,value in members.items():
            assert value==sha(C/name)
            assert Path(name).suffix not in ('.npy','.npz','.kmb','.pt','.dll','.exe','.pkl')
            assert Path(name).name!='spaces.json'
        expected=json.loads(z.read('expected.json'))
        assert expected==read(W/'built.json')
    actual={n:sha(C/'work'/n) if (C/'work'/n).is_file() else None for n in expected}
    diff=[k for k in expected if expected[k]!=actual[k]]
    return dict(source_sha256=sha(R/'source.zip'),source_entries=len(members),source_members=members,
        identical=len(expected)-len(diff),mismatches=diff,products=actual)
def readings():
    rec={};rows=[]
    for p in sorted(W.glob('wsl-*.json')):
        raw=read(p)
        assert not raw['scores'] and raw['official']==read(W/'before.json')['files']
        for k,r in raw['files'].items():
            assert sha(W/(k+'.npz'))==r['sha256']
            assert k not in rec;rec[k]=r
            rows.append(dict(name=k,R=r['shape'][0],B=r['shape'][1],C=r['shape'][2],A=r['shape'][0]*r['shape'][1]+76,
                e1_mHa=1000*r['error_1'],e2_mHa=1000*r['error_2'],gap=r['E_gap'],Lambda=r['Lambda'],lambda_eff=r['lambda_eff'],
                T=r['T_heur'],Q5=r['Q128']['5'],Q6=r['Q128']['6'],chemistry_pass=r['chemistry_pass'],sha256=r['sha256'],report=p.name))
    s=io.StringIO();out=csv.DictWriter(s,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    return rec,s.getvalue().encode()
def evidence():
    assert read(W/'before.json')==read(W/'after.json')
    audit=compare()
    assert not audit['mismatches'] and audit['identical']==45
    assert read(C/'work'/'built.json')==read(W/'built.json')
    rec,table=readings()
    certs={n:receipts(n)for n in names+['chain13','strict13']}
    alt={n:summ(n) for n in ['cmpj5l3','cmpj5l4','cmpj6l3','cmpj6l4','strictSort','full13j5']}
    files={'audit.json':js(dict(certificates=certs,local_only=alt)),'chemistry.csv':table,'replay/comparison.json':js(audit),'input_sources.json':js(orig())}
    for path in W.glob('*.json'):files['measurements/'+path.name]=path
    for name in rec:files['chemistry/'+name+'.npz']=W/(name+'.npz')
    for n in ['norm32','owl32','owl13']:files['chemistry/'+n+'.npz']=W/(n+'.npz')
    for path in (W/'receipts').rglob('*'):
        if path.is_file():files[path.relative_to(W).as_posix()]=path
    for path in L.glob('*.log'):
        if path.stem not in ['queue','pilot38b']:files['logs/'+path.name]=path
    for path in (C/'logs').glob('*.log'):files['replay/logs/'+path.name]=path
    for path in [C/'run.log',C/'work'/'before.json',C/'work'/'after.json',C/'work'/'built.json']:
        files['replay/'+path.name]=path
    for path in R.glob('*.packets.json'):files['packets/'+path.name]=path
    for name in ['independent.py','NOTICE']:files['packets/'+name]=Path(name)
    files['packets/LICENSE']=Path('src/LICENSE')
    files['check_release.py']=Path('check_release.py')
    files['pilot15.py']=Path('pilot15.py')
    files['packets/NOTICE.42']=Path('compiler/NOTICE')
    files['packets/README.txt']=b'Run python -B independent.py /path/to/full32.zip /path/to/best.zip with NumPy. The script selects the arbitrary-payload proof by the name full32.zip. The extra zero-input probe at k>0 is outside the sequential contract for best.zip.\n'
    pack(R/'evidence.zip',files)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='progress':
        x=compare()
        print('checked sources',x['source_entries'],'rebuild',x['identical'],'of',len(x['products']))
        r,t=readings();print(len(r),'readbacks',sum(v['chemistry_pass'] for v in r.values()),'passes')
        for n in names:
            a=summ(n)
            print(n,{k:v for k,v in a.items() if k!='manifest'})
    else:evidence()
