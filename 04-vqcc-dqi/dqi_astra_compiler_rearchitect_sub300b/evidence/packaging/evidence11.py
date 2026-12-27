# SPDX-License-Identifier: Apache-2.0
"""Create the self-checked receipts archive after both gated Google qualifications."""
from pathlib import Path
import math,statistics,json,csv,hashlib,zipfile,sys,io
import os
root=Path(__file__).absolute().parent
os.chdir(root)
def fsha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(d):return hashlib.sha256(d).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvrows(p):return list(csv.DictReader(Path(p).open()))
draft='--test' in sys.argv
files={}
def add(n,p):
    d=p if isinstance(p,bytes) else Path(p).read_bytes()
    path=Path(n).as_posix()
    assert not Path(n).is_absolute() and '..' not in Path(n).parts and ':' not in path
    assert Path(n).suffix.lower() not in ('.kmx','.kmb','.pyd','.dll','.exe','.npz','.so','.pyc','.zip','.qed')
    assert not d.startswith(bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf'))
    assert path not in files,path
    files[path]=d
def tree(src,tag):
    for p in Path(src).rglob('*'):
        if p.is_file()and p.suffix in ('.csv','.json','.txt','.log','.md'):
            add(Path(tag)/p.relative_to(src),p)
add('EVIDENCE.md','receipts/EVIDENCE.md')
add('RESULTS.md','RESULTS.md')
for path in Path('receipts').iterdir():
    if path.name in ('EVIDENCE.md','frontier4.json','find4.log','new19.log','projection.log'):continue
    if path.suffix in ('.txt','.log','.json','.csv') and path.is_file():add(path,path)
for name,version,iso in [('release','nin','ind'),('interim','src','iso')]:
    p=Path(version)
    info=read(p/'expected.json')
    tag=info['sha256'][:16]
    base=p/'receipts'/tag
    assert read(p/'dqi.resources.json')['sha256']==info['sha256']
    h=read(base/'engine.json')
    assert h['verified_shots']==512000 and (h['phase_errors'],h['value_errors'])==(0,0)
    if not draft:
        g=read(base/'official.json')
        assert g['draws']==h['draws'][:3] and g['verified_shots']==307200
        assert read(base/'results.json')['matched_salts']==3 and len(read(base/'independent.json')['official'])==3
        assert len(csvrows(base/'draws.csv'))==8
    add(name+'/expected.json',p/'expected.json')
    add(name+'/dqi.resources.json',p/'dqi.resources.json')
    tree(base,name+'/draws')
    for folder in ('cache11','accounting','counts','detail'):
        tree(p/'receipts'/folder,name+'/'+folder)
    add(name+'/projected_guards.csv',p/'receipts/projected_guards.csv')
    for path in (Path(iso)/'receipts').glob('*.json'):add(name+'/units/'+path.name,path)
    for path in (Path(iso)/'stack').glob('*.json'):add(name+'/stack/'+path.name,path)
    for path in (Path(iso)/'stack/local').glob('*.resources.json'):add(name+'/stack/local/'+path.name,path)
    add(name+'/stack/jet-interfaces.json',p/'jet/interfaces.json')
    assert read(Path(iso)/'dqi.resources.json')==read(p/'dqi.resources.json')
    rows=csvrows(p/'receipts/detail/charged-stages.csv')
    assert sum(int(x['static']) for x in rows[:-1])==info['static_T']==int(rows[-1]['static'])
    for i,k in enumerate(['default','A','B','C','D']):
        assert math.isclose(sum(float(x[k])for x in rows[:-1]),h['draws'][i]['toffoli_count'],abs_tol=1e-8,rel_tol=0)
        draw=read(base/f'engine-{i}.json')
        assert draw['circuit_sha256']==info['sha256'] and draw['num_bits']<699050 and draw['num_qubits']==889
        assert sum(draw['shot_operation_counts'][key]for key in ('CCX','CCZ','CSWAP'))/102400==float(rows[-1][k])
assert read('nin/expected.json')['sha256']==fsha('dqi.kmb')
assert read('receipts/rebuild19.json')['source_sha256']==fsha('source.zip')
assert read('receipts/rebuild.json')['source_sha256']==fsha('tmp/interim-source.zip')
with zipfile.ZipFile('tmp/interim-source.zip') as s,zipfile.ZipFile('source.zip') as z:
    assert z.testzip() is None and s.testzip() is None
    for n in s.namelist():
        if n not in z.namelist() or s.read(n)!=z.read(n):add('interim/source-overlay/'+n,s.read(n))
    omit=sorted(set(z.namelist())-set(s.namelist()))
    add('interim/remove.txt',('\n'.join(omit)+'\n').encode())
    assert len(omit)==4
    for name in ('LICENSE','NOTICE','SOURCES.sha256'):add('release/'+name,z.read(name))
    for ln in z.read('SOURCES.sha256').decode().splitlines():
        h,n=ln.split('  ',1)
        assert sha(z.read(n))==h
for n in ('guard11.rs','details.py','check11.py','sites19.py','compare19.py'):
    add('analysis/'+n,Path('nin')/n)
for n in ('probe.rs','diagnostic_tags.py','diagnose11.py','stack/code/diag.py','tmp/tapes.bin'):
    add('diagnostic/'+n.removeprefix('tmp/'),Path('src')/n)
for n in ('live11.py','proof19.py','direct11.py','ray11.py','splitrisk11.py','compare_cells.py','sites11.py'):
    add('analysis/'+n,Path('src')/n)
for n in ('frontier.cpp','raw4.cpp','survey.cpp','projection.cpp','compatible.cpp','norms.cpp','quotient.cpp','layered11.py','lastcut.py','lastcut.cpp','receipts/norm-planes.txt','receipts/orbit-planes.txt','receipts/narrow4.txt','tmp/cuts.txt','tmp/front12.txt'):
    add('search/'+n,Path('src')/n)
for n in ('report11.py','evidence11.py','rebuild19.py'):
    add('packaging/'+n,n)
for d,ref in [('164f700eac81b46d',[419,409,400,432,403,440]),('c5e3d34797b6ed2f',[419,409,400,432,403,440]),('5c920ae3b62dc631',[419,409,400,432,403,440]),('ef75dc9519312553',[0,0,0,0,0,426]),('a4b2e8ef3c0135dc',[0,0,0,0,0,426])]:
    rr=read('receipts/replay-'+d+'.json')
    assert rr['shots']==1536 and [len(x['wrong_bits']) for x in rr['cases']]==ref
    for i,x in enumerate(rr['cases']):
        assert x['self_check']==[] and not x['failed_phase_lanes']
        assert x['syndrome_sha256']==read('receipts/replay-164f700eac81b46d.json')['cases'][i]['syndrome_sha256']
        assert x['masks_sha256']==read('receipts/replay-164f700eac81b46d.json')['cases'][i]['masks_sha256']
add('FILES.sha256',''.join(sha(d)+'  '+n+'\n' for n,d in sorted(files.items())).encode())
if not draft:
    target='evidence.zip'
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED)as z:
        for n,d in sorted(files.items()):
            v=zipfile.ZipInfo(n,(2026,12,26,0,0,0))
            v.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(v,d)
    with zipfile.ZipFile(target)as z:
        assert z.testzip()is None and len(z.namelist())==len(files)
        for ln in z.read('FILES.sha256').decode().splitlines():
            h,n=ln.split('  ',1)
            assert sha(z.read(n))==h
    Path('SHA256SUMS.txt').write_text(''.join(fsha(n)+'  '+n+'\n' for n in ('dqi.kmb','source.zip','evidence.zip','RESULTS.md')),encoding='ascii',newline='\n')
print('verified',len(files),'entries',sum(len(v)for v in files.values()),'bytes precompression, draft',draft)
