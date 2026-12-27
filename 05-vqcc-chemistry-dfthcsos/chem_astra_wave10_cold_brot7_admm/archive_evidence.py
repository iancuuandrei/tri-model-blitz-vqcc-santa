# SPDX-License-Identifier: Apache-2.0
from create_source import *
from pathlib import Path
import numpy as np
import csv,os
root=Path.cwd()
e=Path('release')
w=Path('work')
replay=Path('replay/work')
def content(rows):
    for p in (w.glob('*.json')):
        yield p,'measurements/'+p.name
    for p in Path('logs').iterdir():
        if p.suffix in ('.log','.csv') and p.stat().st_size>0:
            yield p,'logs/'+p.name
    for p in Path('replay/logs').glob('*.log'):
        yield p,'rebuild/logs/'+p.name
    for name in ['rebuild.json','replay-stage1.json','source-comparison.json','before.json','after.json','final-metrics.json','fin-metrics.json']:
        yield replay/name,'rebuild/'+name
    for row in rows:
        path=w/(row['name']+'.npz')
        assert digest(path)==row['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert int(z['brot'])==7
            assert np.array_equal(z['W'].shape,[int(row[k]) for k in ('R','B','C')])
        yield path,'diagnostic-tables/'+path.name
    for p in [e/'METHOD.md',e/'accuracy.html',w/'results.csv',w/'run-manifest.sha256']:
        yield p,p.name
def validate_zip(zfile):
    with zipfile.ZipFile(zfile) as z:
        assert not z.testzip()
        names=z.namelist()
        assert len(names)==len(set(names))
        assert not any('..' in p or p.startswith('/') or p.endswith(('.kmb','.dll','.exe','spaces.json')) for p in names)
        if zfile.stem=='source':
            assert not any(p.endswith(('.npz','.npy')) for p in names)
            assert all((root/p).read_bytes()==z.read(p) for p in names)
        print(zfile,len(names),'files',flush=True)
def main():
    rows=list(csv.DictReader((w/'results.csv').open()))
    assert not any(r['eligible_to_compile']=='True' for r in rows) and not (e/'best.zip').exists()
    exp=json.loads(Path('src/expected.json').read_text())
    actual=json.loads((replay/'rebuild.json').read_text())
    assert len(exp)==actual['checked'] and actual['sha256']==exp and not actual['mismatches']
    assert all(digest(w/f)==digest(replay/f)==h for f,h in exp.items())
    assert digest(e/'source.zip')==json.loads((replay/'source-comparison.json').read_text())['source_zip']
    assert (replay/'before.json').read_bytes()==(replay/'after.json').read_bytes()
    manifest={p.name:digest(p) for p in sorted(w.iterdir()) if p.is_file() and p.suffix in ('.npz','.npy','.json','.csv')}
    (w/'run-manifest.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in manifest.items()),encoding='ascii')
    pairs=list(content(rows))
    write_archive(e/'evidence.zip',pairs)
    validate_zip(e/'source.zip');validate_zip(e/'evidence.zip')
    files=[e/i for i in ('source.zip','evidence.zip','METHOD.md','accuracy.html')]
    text=''.join(f'{digest(p)}  {p.name}\n' for p in files)
    (e/'SHA256SUMS.txt').write_text(text,encoding='ascii')
    print(text)
if __name__=='__main__':main()
