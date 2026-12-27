# SPDX-License-Identifier: Apache-2.0
"""Bundle the exact rebuild inputs and isolated, optional follow-up experiments."""
from pathlib import Path
import json,shutil,hashlib,zipfile
from archive import write_zip,sha,dump
def get(path):return json.loads(Path(path).read_text())
def main():
    core=Path('core.source.zip')
    if not core.exists():
        shutil.copyfile('source.zip',core)
        shutil.copyfile('source-inventory.json','core-inventory.json')
    inventory=get('core-inventory.json')
    assert inventory['archive']==sha(core)=='54aa04db2d04fdcf54753f212401f7fe63e4628d42af5cc48cf244f280c60a9e'
    names=['strict_unchanged_table','best_symmetry_opt','raw_check']
    receipts=[get(f+'.receipt.json') for f in names]
    assert sha('best.zip')==sha('best_symmetry_opt.zip')
    for s,r in zip(names,receipts):
        rb=get('clean_rebuild/'+s+'.rebuild.json')
        assert rb['matched']==16 and rb['archive_match'] and rb['member_sha256']==r['sha256']
        assert sha(s+'.zip')==r['zip_sha256']==rb['archive_sha256']
        if s!='raw_check':
            negative=get(s+'.negative.json')
            assert negative['mutations_rejected']==240 and negative['ccx']==r['ccx_pass']
            assert r['total_shots']==234048 and all(t['peak_KiB']<2*1024*1024 for t in r['salts'])
    a,b,c=receipts
    lines=['Each CLI run passed 78,016 shots, for 234,048 per family and 468,096 total. The independent salts are recorded in the invocation logs. The Google CLI omits the salt from its JSON, so files for a given family have identical contents.','','| Salt | Original score | Optimized score | Original peak KiB | Optimized peak KiB |','|---|---:|---:|---:|---:|']
    for x,y in zip(a['salts'],b['salts']):
        assert x['salt']==y['salt']
        lines.append(f"| {x['salt']} | {x['score']} | {y['score']} | {x['peak_KiB']:,} | {y['peak_KiB']:,} |")
    p=Path('METHOD.md')
    text=p.read_text(encoding='utf-8').replace('RECEIPTS_HERE','\n'.join(lines))
    assert all(t in text for t in lines)
    assert 'RECEIPTS_HERE' not in text
    p.write_bytes(text.encode('utf-8'))
    readme=Path('README.md')
    text=readme.read_text(encoding='utf-8').replace(' -Wl,--export-all-symbols extras/'," '-Wl,--export-all-symbols' extras/")
    readme.write_bytes(text.encode('utf-8'))
    # All root-level sources from the original build are kept byte-identical.
    src=[(f,Path('clean_rebuild')/f) for f in sorted(inventory['files'])]
    assert len(src)==48
    with zipfile.ZipFile(core) as z:
        for f,path in src:assert sha(path)==inventory['files'][f] and z.read(f)==path.read_bytes()
    src+=[(p,Path(p))for p in ['README.md','METHOD.md','NOTICE']]
    src+=[('extras/'+p,Path(p)) for p in ['audit.py','ranklift.py','ablation.py','gl_demo.py','shear.cc']]
    assert not any(n.endswith(('.kmb','.plan','.exe','.dll','.so','.basis.json','spaces.json'))for n,p in src)
    write_zip('source.zip',src)
    with zipfile.ZipFile('source.zip') as z:
        assert all(hashlib.sha256(z.read(p)).hexdigest()==v for p,v in inventory['files'].items())
    dump('source-inventory.json',dict(archive=sha('source.zip'),rebuilt_core=sha(core),
            verified_unchanged_core_members=len(inventory['files']),files={n:sha(p)for n,p in src}))
    assert all(t['no_two_gate_prefix'] and t['lower_bound_reached'] for t in get('ranklift.json'))
    assert get('scatter/shears.json')['saving']==0
    assert sum(t['ccx_nonidentity']for t in get('scatter/shears.json')['rows'])==get('dc/ablation.json')['totals']['masked']
    assert get('audit.json')['compiled']['best_symmetry_opt']['per_k']==b['per_k']
    for i in range(15):
        assert f"| {i} | " in Path('METHOD.md').read_text(encoding='utf-8')
    results=dict(strict=a,optimized=b,raw_fixture=c,source=sha('source.zip'),best=sha('best.zip'),
      savings_vs_strict=a['ccx_pass']-b['ccx_pass'],savings_vs_prior_self_contained=3466-b['ccx_pass'],
      over_calibrated=b['ccx_pass']-3398,over_3199=b['ccx_pass']-3199,
      experimental_controls=get('audit.json'),raw_input=get('fixture.npz.json'))
    dump('RESULTS.json',results)
    files=[Path(s) for s in '''METHOD.md README.md NOTICE RESULTS.json audit.json fixture.npz.json rowstudy.json scan.json ranklift.json
    dc/ablation.json scatter/shears.json source-inventory.json core-inventory.json official.sha256
    axis_check.proof.json rebuild.log strict.verify.log sym.verify.log strict.negative.log sym.negative.log
    runs/axis/analysis.json runs/gl/analysis.json runs/rows/analysis.json runs/both/analysis.json'''.split()]
    files+=[Path(f) for n in names for f in (n+'.proof.json',n+'.receipt.json','clean_rebuild/'+n+'.rebuild.json')]
    files+=[Path(n+'.negative.json') for n in names[:2]]
    files+=sorted(p for p in Path('receipts').rglob('*') if p.is_file())
    write_zip('evidence.zip',[(f.as_posix(),f)for f in files])
    files=[Path(f)for f in 'best.zip best_symmetry_opt.zip strict_unchanged_table.zip source.zip core.source.zip evidence.zip METHOD.md README.md RESULTS.json'.split()]
    Path('SHA256SUMS.txt').write_bytes(''.join(f'{sha(f)}  {f.name}\n'for f in files).encode())
    print('ARTIFACTS VALID',len(src),'source members')
    print(Path('SHA256SUMS.txt').read_text())
if __name__=='__main__':main()
