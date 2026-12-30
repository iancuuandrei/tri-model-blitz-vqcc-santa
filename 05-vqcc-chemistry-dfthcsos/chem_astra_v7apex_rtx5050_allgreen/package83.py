# SPDX-License-Identifier: Apache-2.0
"""Package source, measured chemistry receipts and native JSON proofs without model seeds."""
from pathlib import Path
import csv,hashlib,json,zipfile,ast
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def zipped(filename,paths):
    with zipfile.ZipFile(filename,'w') as archive:
        for f in sorted(paths):
            item=zipfile.ZipInfo(f.as_posix(),(2026,1,1,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(item,f.read_bytes(),compresslevel=5)
    with zipfile.ZipFile(filename) as archive:
        assert archive.testzip() is None
        for f in paths:
            assert sha(f)==hashlib.sha256(archive.read(f.as_posix())).hexdigest()
def sources():
    skip=set('adapt configure speed83 deep_lock verify_tables follow joint'.split())
    src={p for p in Path('.').glob('*.py') if p.stem not in skip}
    for p in src:ast.parse(p.read_text(encoding='utf8'))
    src.update(Path('.').glob('*.cpp'))
    src.update(map(Path,['LICENSE','NOTICE','REPRODUCE.md','EXPERIMENTS.md','tree_max_followers.npy']))
    assert sha('tree_max_followers.npy')=='976494b67a51573968fd15c8198433ec6dbe9ea0d166e17aa5e38b4e739206c6'
    assert all(p.suffix not in ['.npz','.dll','.kmb'] for p in src)
    zipped('source.zip',src)
    return src
def package():
    src=sources()
    rows=list(csv.DictReader(open('trials.csv',encoding='utf8')))
    Path('results/helpers.jsonl').write_bytes(Path('helpers.jsonl').read_bytes())
    data={Path(f) for f in ['trials.csv','projections.csv','gpu_stages.csv','devices.csv','gpu_final.csv','gpu_postrun.csv','independent_recheck.json','RESULTS.md','results/winners.json','results/diagnostics.json','results/overview.json','results/build.json','results/helpers.jsonl']}
    data.update(Path('.').glob('submission_*.*'))
    data.update(Path('runs').glob('*/*/report.json'))
    data.update(Path('runs').glob('*/continuous/rounding_*/report.json'))
    official=set()
    for r in rows:
        path=Path(r['archive'])
        official.add(path.parent/'dfthc_math.json')
        if r['passed']=='True':
            assert sha(path)==r['sha256']
            official.add(path)
            for ext in ('.official.json','.constraints.json','.widths.json','.emitted_ccx.json'):
                official.add(path.with_suffix(ext))
    data.update(official)
    for f in sorted(data):
        if f.name.endswith('.emitted_ccx.json'):
            obj=json.loads(f.read_text())
            assert obj['archive_sha256']==sha(f.with_name(f.name.replace('.emitted_ccx.json','.npz')))
            for t in obj['loaders']:
                p=Path(t['trace'])
                assert t['trace_sha256']==sha(p),(f,p)
                data.add(p)
    for d in json.loads(Path('results/diagnostics.json').read_text()):
        for t in d.get('loaders',[])+d.get('structured_traces',[]):data.add(Path(t['trace']))
    manifest=data|src|{Path('source.zip'),Path('proof_best.zip')}
    if Path('comparisons.html').exists():manifest.add(Path('comparisons.html'))
    with open('SHA256SUMS.txt','w',encoding='ascii',newline='\n') as f:
        for p in sorted(manifest):
            assert p.is_file() and p.suffix!='.kmb'
            print(sha(p)+'  '+p.as_posix(),file=f)
    for line in Path('SHA256SUMS.txt').read_text().splitlines():
        h,p=line.split('  ',1);assert sha(p)==h
    print('verified',len(src),'source members and',len(manifest),'digest entries')
if __name__=='__main__':package()



