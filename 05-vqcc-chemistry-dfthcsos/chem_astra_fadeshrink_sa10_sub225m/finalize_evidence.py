# SPDX-License-Identifier: Apache-2.0
"""Refresh the second fixed-span relaxation, then audit the two final archives."""
from release import *
import io
def main():
    before=j('RESULTS.json')
    bound=j('partition-bound.json')
    assert len(bound)==15
    a=before['measurements']['two_block']
    assert all(v==bound[k] for k,v in a.items())
    before['measurements']['two_block']=bound
    assert before['selected']==validate_family('best')
    assert before['control']['measured']==validate_family('exploratory')
    spec=j('expected.json')
    assert sha('best.zip')==spec['best_zip']==sha('replay/best.zip')
    assert j('replay/trained.json')==spec['training']
    sums={f:h for h,f in (ln.split() for ln in Path('SHA256SUMS.txt').read_text().splitlines())}
    assert all(sha(f)==h for f,h in sums.items())
    revision={'RESULTS.json':(json.dumps(before,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'),
        'evidence/partition-bound.json':Path('partition-bound.json').read_bytes(),
        'evidence/partition-bound.log':Path('partition-bound.log').read_bytes()}
    with zipfile.ZipFile('source.zip') as s,zipfile.ZipFile('source.final.zip','w') as new:
        assert set(revision)<=set(s.namelist())
        for info in s.infolist():
            name=info.filename
            body=revision[name] if name in revision else s.read(name)
            new.writestr(info,body)
    with zipfile.ZipFile('source.final.zip') as s,zipfile.ZipFile('source.zip') as old:
        assert s.testzip() is None and old.testzip() is None and len(set(s.namelist()))==len(s.infolist())
        assert all(s.read(n)==old.read(n) for n in s.namelist() if n not in revision)
        assert all(s.read(n)==v for n,v in revision.items())
        assert all(s.read(f)==Path(f).read_bytes() for f in ('METHOD.md','README.md','expected.json','LICENSE','production.py','rom.py','grouped.py'))
        for f in s.namelist():
            if f.endswith('.py'):ast.parse(s.read(f).decode('utf8'))
        assert json.loads(s.read('RESULTS.json'))==before
        assert json.loads(s.read('expected.json'))==spec
        assert json.loads(s.read('evidence/replay/repeat-zip.json'))['zip_equal']
        print('verified',len(s.infolist()),'source and evidence members')
    Path('RESULTS.json').write_bytes(revision['RESULTS.json'])
    Path('source.final.zip').replace('source.zip')
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f}\n' for f in sums))
    for line in Path('SHA256SUMS.txt').read_text().splitlines():
        h,f=line.split();assert sha(f)==h
    print(Path('SHA256SUMS.txt').read_text())
    print('ALL CHECKS PASS')
if __name__=='__main__':main()
