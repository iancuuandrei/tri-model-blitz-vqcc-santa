# SPDX-License-Identifier: Apache-2.0
"""Check the deliverable against the local receipts and package hashes."""
from pathlib import Path
import ast, csv, io, json, zipfile
from prepare import sha, ROOT, PROJECT

def read(p):
    return json.loads(p.read_bytes())

def inspect_zip(z, nesting=0):
    assert nesting<=1
    assert z.testzip() is None
    n=0
    for name in z.namelist():
        path=Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert path.name.lower() not in {'ja_terms.py','jb_terms.py'}
        assert path.suffix.lower() not in {'.kmb','.kmx','.npz','.so','.exe','.dll','.pkl','.whl','.pyc'}
        if path.suffix.lower()=='.zip' or path.name=='source_zip':
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as src:
                n+=inspect_zip(src,nesting+1)
        n+=1
    return n

def main():
    for src in ROOT.glob('*.py'):
        ast.parse(src.read_text(encoding='utf-8'),filename=str(src))
    dataset=read(ROOT/'results.json')
    assert dataset['chosen']=='hybrid'
    default=dataset['official']
    receipts=ROOT/'receipts'
    members=dataset['variants']
    assert [v['name'] for v in members]==['hybrid','early']
    assert [len(v['engine']) for v in members]==[3,3]
    assert [len(v['official']) for v in members]==[3,1]
    assert all(r['value_errors']==r['phase_errors']==0 for r in members[0]['official'])
    assert all(v['Q']==889 for v in members)
    assert default['verified_shots']==102400
    assert default['circuit_sha256']==sha(ROOT/'dqi.kmb')
    assert sum(r['charged_sum'] for r in members[0]['stages'])/default['verified_shots']==default['toffoli_count']
    assert read(receipts/'hybrid/stages.json')['matches_official']
    for v in members:
        assert sum(r['static_T'] for r in v['stages'])==v['static']
        assert sum(r['ops'] for r in v['stages'])==v['ops']
        assert v['sha']==sha(ROOT/v['file'])
        stat=read((ROOT/v['file']).with_suffix('.resources.json'))
        assert stat['qhdl']['recolour_Q']==stat['qhdl']['model_peak']==stat['google_stage_envelope']['peak']==v['Q']
        d=receipts/v['name']
        sweeps=read(d/'sweep.json')
        assert sweeps['shots']==307200 and sweeps['sha256']==v['sha']
        with (d/'predicted.csv').open() as f:
            points=list(csv.DictReader(f))
            assert [int(r['Q']) for r in points]==list(range(885,941))
            assert [int(r['Q']) for r in points if r['T']]==list(range(889,941))
            assert int(read(d/'prediction.json')['best']['Q'])==889
    cross=read(receipts/'cross-draw.json')
    assert cross['hashes']=={v['name']:v['sha'] for v in members}
    rank=read(receipts/'paired-1/rank.json')
    assert rank['base']['sha256']==members[0]['sha'] and rank['candidate']['sha256']==members[1]['sha']
    pins=read(ROOT/'provenance.json')
    with zipfile.ZipFile(ROOT/'source.zip') as z:
        count=inspect_zip(z)
        for rel,want in pins['files'].items():
            if rel.startswith('04-google-quantum-vqcc/data/official/'):
                assert want==sha(PROJECT.parent/rel)
            else:
                import hashlib
                assert hashlib.sha256(z.read(rel)).hexdigest()==want,rel
        for p in list(ROOT.glob('*.py')) + list(ROOT.glob('*.sh')):
            assert z.read(p.relative_to(PROJECT.parent).as_posix())==p.read_bytes(),p.name
    print('Checked source archive including nested sources',count,'entries')
    files=[ROOT/n for n in ('dqi.kmb','source.zip','README.md','METHOD.md','REBUILD.md','NOTICE','LICENSE','provenance.json','results.json','gate_limits.csv','resources.html','scoring.json','google_controls.json','tower_terms.json','pair_test.json','test_post.log')]
    for v in members:
        member=ROOT/v['file']
        files.extend([member,member.with_suffix('.resources.json'),member.parent/'sweep.csv',member.parent/'sweep_minimum.json',member.parent/'post.json'])
    files.extend(p for p in receipts.rglob('*') if p.suffix in ('.json','.csv'))
    with (ROOT/'SHA256SUMS.txt').open('w',newline='\n') as f:
        for path in sorted(set(files)):
            assert path.resolve().is_relative_to(ROOT)
            f.write(sha(path)+'  '+path.relative_to(ROOT).as_posix()+'\n')
    print(len(set(files)),'release checksums')
if __name__=='__main__':main()
