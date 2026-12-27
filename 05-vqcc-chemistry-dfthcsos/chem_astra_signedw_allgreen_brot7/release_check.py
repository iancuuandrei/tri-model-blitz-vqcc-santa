# SPDX-License-Identifier: Apache-2.0
"""Audit the read-only post-build receipts and prepare reproducible evidence."""
from pathlib import Path
import hashlib,json,zipfile,sys
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def js(f):return json.loads(Path(f).read_text())
def write(f,obj):Path(f).write_bytes((json.dumps(obj,indent=2,ensure_ascii=False)+'\n').encode())
def archive(dst,files):
    with zipfile.ZipFile(dst,'w') as f:
        for name,path in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            f.writestr(info,Path(path).read_bytes())
    with zipfile.ZipFile(dst) as z:
        assert len(z.infolist())==len(files) and z.testzip() is None
        for name,path in files.items():assert z.read(name)==Path(path).read_bytes()
def provenance(a,b):
    source=Path('release/source.zip')
    checked={}
    with zipfile.ZipFile(source) as f:
        files=f.namelist()
        assert len(files)==len(set(files))
        for path in files:
            assert f.read(path)==Path(path).read_bytes()==(Path('replay')/path).read_bytes(),path
            assert Path(path).suffix not in ('.npz','.npy','.so','.exe','.dll','.plan','.kmb','.json','.zip')
            if path.endswith(('.py','.cc','.inc','.sh')):
                assert all(n not in f.read(path) for n in (b'guarded.npz',b'spaces.json',b'fixture.npz'))
        for path,dir0 in [(a,'math27'),(b,'compiler')]:
            with zipfile.ZipFile(path) as upstream:
                copied=[k for k in files if k.startswith(dir0+'/') and k.split('/')[1] in upstream.namelist()]
                assert all(f.read(k)==upstream.read(k.split('/')[1]) for k in copied)
                checked[dir0]=dict(origin=str(path),source_members={k:sha(k) for k in copied})
        hashes={k:sha(k) for k in files}
    rec=dict(count=len(files),source_sha256=sha(source),members=hashes,upstream=checked,
        official_inputs=js('best-official.json')['official'],arrays_in_source=0)
    write('source-manifest.json',rec)
    print('source',rec['count'],rec['source_sha256'])
def finish():
    receipt=js('research-evidence.json')
    assert receipt['passed']==0 and all('26.6452 mHa' in r['result']['error']for r in receipt['salts'])
    output=Path('release/FAILED_CHEMISTRY/best.zip')
    assert sha(output)==sha('compiler/research.zip')==receipt['archive']['zip_sha256']
    matches=js('replay/rebuild.json')
    assert matches['matched']==16 and matches['archive_match'] and matches['archive_sha256']==sha(output)
    assert matches['member_sha256']==receipt['archive']['sha256']
    numerical={}
    for path in ('reference.npz','density.npy','expanded.npz','wide0.npz','wide1.npz','wide2.npz','cut151_0.npz',
        'cut136_0.npz','cut127_0.npz','end0.npz','end1.npz','end-continuous.npz','long0.npz','long1.npz','long2.npz',
        'long-continuous.npz','absfull-noise.npz','absfull.npz','bestedit.npz','bestedit-p210.npz','bestedit-p210r.npz',
        'bestedit-measured.npz','bestedit-table.npz'):
        val=sha(path)
        assert val==sha(Path('replay')/path),path
        numerical[path]=val
    write('release/rebuild.json',{**matches,'cold_training_products':numerical,'matched_training_files':len(numerical)})
    fields='''best-official.json research-evidence.json bestedit-table-dead.json bestedit-table-invariance.json bestedit-table-floor.json
    bestedit-table-nine-block.json bestedit-table-rectangles.json bestedit-attempts.json bestedit-selection.json bestedit-p210r.json
    long-continuous-trees.json long-continuous.json selection.json official-check.json early-official.json
    compiler/research.proof.json compiler/research.negative.json compiler/research.receipt.json compiler/plans_research/summary.json
    source-manifest.json compiler/official.sha256 diagnostic-evidence.json
    raw.log expand.log hierarchy.log long.log trial.log mutual.log secondary.log polish.log complete.log bestcompile.log
    bestofficial.log invariance.log blockfloor.log floor2.log official-salts.log cold_replay.log cold_replay.err retry.log
    long_replay.log secondary_replay.log secondary_replay.err stable.log redo.log'''.split()
    files={s:Path(s)for s in fields}
    for path in Path('compiler/receipts/research').glob('*'):
        if path.is_file():files[path.as_posix()]=path
    for path in Path('compiler/plans_research').glob('paired*.txt'):files[path.as_posix()]=path
    files['rebuild.json']=Path('release/rebuild.json')
    files['METHOD.md']=Path('release/METHOD.md')
    archive('release/evidence.zip',files)
    outputs=['source.zip','FAILED_CHEMISTRY/best.zip','evidence.zip','rebuild.json','METHOD.md','research-evidence.json']
    Path('release/research-evidence.json').write_bytes(Path('research-evidence.json').read_bytes())
    listing=''.join(sha(Path('release')/s)+'  '+s+'\n'for s in outputs)
    Path('release/SHA256SUMS').write_bytes(listing.encode())
    print('matched training products',len(numerical),'output members',matches['matched'],'evidence',len(files))
    print(listing)
if __name__=='__main__':
    provenance(*sys.argv[1:3])
    if len(sys.argv)>3:finish()
