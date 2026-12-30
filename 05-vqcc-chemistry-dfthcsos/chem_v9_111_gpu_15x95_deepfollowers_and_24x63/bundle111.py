# SPDX-License-Identifier: Apache-2.0
"""Package numerical handoff, scripts and digest manifest. No deployment."""
import io,json,hashlib,zipfile
from pathlib import Path
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    report=json.loads(Path('results.json').read_text())
    rows=json.loads(Path('raw_replay.json').read_text())['checks']
    handoff=json.loads(Path('loader_handoff.json').read_text())
    audited=json.loads(Path('handoff_check.json').read_text())
    assert audited['artifact_sha256']==digest(Path('loader_handoff.json').read_bytes())
    passed={Path(r['file']).name:r['sha256'] for r in rows if r['strict_pass']}
    assert passed==audited['verified']=={f.name:digest(f.read_bytes()) for f in Path('exports').glob('*.npz')}
    assert len(passed)==len(handoff['exports'])==report['total_exports']
    assert audited['split_batch_address_checks']==len(passed)*1501*15*2
    for name,m in report['exports'].items():
        assert passed[name+'.npz']==m['sha256']
        assert m['zero_carriers']==75 and m['strict_pass'] and m['chemistry_pass']
        assert set(m['terminal'])=={k['batch'] for k in m['masks'] if k['all_raw_zero'] and m['ranks']['M16'][k['batch']]<=16}
    assert set(range(6,12))<=set(report['distinct_reduced_counts'])
    assert report['resources']['cpu_working_set_peak_bytes']<=850000000
    assert report['resources']['release']['baseline_restored']
    src=[p for p in Path('.').iterdir() if p.suffix in ('.py','.cpp','.ps1','.cu')]
    documents=[Path(n) for n in ('RESULTS.md','results.json','raw_replay.json','continuous_replay.json','loader_handoff.json','handoff_check.json','selection.json','ranks.html','REPRODUCE.md','LICENSE','NOTICE','NOTICE101','release.json','events.jsonl','inputs.json')]
    inputs=[p for p in Path('exports').glob('*.npz')]+list(Path('checkpoints').glob('24_63_24.*'))+list(Path('runs').glob('push24_*.npz'))
    inputs+=list(Path('runs').glob('blend24_*.npz'))
    paths=sorted(set(src+documents+inputs))
    records={p.as_posix():digest(p.read_bytes()) for p in paths}
    manifest=Path('SHA256SUMS.txt')
    manifest.write_text(''.join(f'{v}  {k}\n' for k,v in records.items()),encoding='ascii')
    f=Path('numerical_handoff111.zip')
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths+[manifest]:z.write(p,p.as_posix())
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        for n,d in records.items():assert digest(z.read(n))==d
    data=dict(archive=f.name,sha256=digest(f.read_bytes()),members=len(paths)+1,verified_exports=len(passed),complete=True)
    Path('bundle.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
if __name__=='__main__':main()
