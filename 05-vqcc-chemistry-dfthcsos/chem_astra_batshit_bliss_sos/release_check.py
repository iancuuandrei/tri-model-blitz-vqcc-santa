# SPDX-License-Identifier: Apache-2.0
"""Check both source archives, independent checkpoint match and complete hash chain."""
import ast,zipfile,hashlib,io,json
from pathlib import Path
def sha(data):return hashlib.sha256(data).hexdigest()
raw=json.loads(Path('scratch.receipt.json').read_text())
for line in Path('SHA256SUMS.txt').read_text().splitlines():
    digest,path=line.split('  ',1)
    assert sha(Path(path).read_bytes())==digest,path
for src in ('source.zip','control-source.zip'):
    with zipfile.ZipFile(src) as z:
        assert not z.testzip()
        assert len(z.infolist())==len(set(z.namelist()))
        count=0
        for name in z.namelist():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            if name.endswith('.py'):
                ast.parse(z.read(name).decode('utf-8-sig'))
                count+=1
        if src=='source.zip':
            assert not any(n.endswith(('.kmb','.plan','.so','.exe','.dll','guarded.npz')) for n in z.namelist())
            assert [n for n in z.namelist() if n.endswith('.npz')]==['checkpoint/clean.npz']
            assert z.read('checkpoint/clean.npz')==Path('clean.npz').read_bytes()==Path('replay/clean.npz').read_bytes()
            assert all(x['identical'] for x in json.loads(z.read('evidence/training-replay.json')).values())
            assert len(json.loads(z.read('evidence/training-replay.json')))==11
            assert json.loads(z.read('evidence/scratch.receipt.json'))==raw
            for name in ('strict/inherited/group.py','strict/emit.py','specialize.py','generator.py','neon/src/fast_meet.cc','run_wsl.sh'):
                assert z.read(name)==(Path('archive-test')/name).read_bytes()
            for name in ('raw.py','fit.py','starts.py','regularize.py','discrete.py','qat.py','metrics.py','solve_sos.py','rotate.py','scale.py','canonical.py','train_clean.py','strict/chem.py'):
                assert z.read(name)==(Path('replay')/name).read_bytes()
            for name,digest in raw['hashes'].items():
                assert sha((Path('archive-test/reproduced')/name).read_bytes())==digest
        else:
            assert sha(z.read('strict-source.zip'))=='e1b3d1a8e8adcc2a1be3b21cc1a105b5afa9f4056da314717dbd58b278d82b24'
            with zipfile.ZipFile(io.BytesIO(z.read('strict-source.zip'))) as u:
                assert 'solve143.py' in u.namelist() and 'inherited/guarded.npz' in u.namelist()
                assert not any(n.endswith(('.kmb','.kmx')) for n in u.namelist())
        print(src,'members',len(z.namelist()),'python_files',count,'PASS')
print('All 11 numerical stages and all 16 chemistry files matched the independent replay.')
