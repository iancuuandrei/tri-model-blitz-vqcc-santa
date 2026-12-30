# SPDX-License-Identifier: Apache-2.0
"""Reproducible source archive, source and run digests. No archived weights in source."""
import hashlib,sys,zipfile,json,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def paths():
    return [p for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt'
            and '__pycache__' not in p.parts and '.ruff_cache' not in p.parts]
def files():
    return {p.relative_to(HERE).as_posix():sha(p) for p in paths()}
def table_files():
    summary=json.loads((HERE/'readback.json').read_text())
    assert not summary['torch_imported'] and summary['max_difference']<2e-10
    assert summary['count']==len(list(HERE.rglob('*.npz')))==len(summary['receipts'])
    public={r['archive']:r for r in summary['receipts'] if r['archive'].startswith('submission_')}
    with (HERE/'releases.csv').open() as f:ledger={r['archive']:r for r in csv.DictReader(f)}
    assert len(public)==summary['public'] and public.keys()==ledger.keys()
    assert set(public)=={p.name for p in HERE.glob('submission_*.npz')}
    out=[HERE/'releases.csv',HERE/'LICENSE',HERE/'NOTICE',*sorted((HERE/'notices').glob('*'))]
    for name,r in sorted(public.items()):
        path=HERE/name
        assert r['gate'] and r['canonical'] and sha(path)==ledger[name]['sha256']==r['archive_sha256']
        assert r['process']['pid'] in summary.get('auditor_pids',[summary['pid']]) and not r['process']['torch_imported']
        out.append(path)
        for suffix in ('.json','.cost.json','.fans.json','.official.json','.schedule.json'):
            out.append(path.with_suffix(suffix))
        if ledger[name]['followers']:
            out.append(path.with_suffix('.constraints.json'))
        assert r['official']==json.loads(path.with_suffix('.official.json').read_text())['official']
    with (HERE/'strict_variants.csv').open() as f: variants=list(csv.DictReader(f))
    out.append(HERE/'strict_variants.csv')
    accepted={r['archive_sha256'] for r in summary['receipts'] if r['gate']}
    assert len(variants)==len(accepted) and {v['archive_sha256'] for v in variants}==accepted
    for v in variants:
        p=HERE/v['file']
        assert sha(p)==v['archive_sha256']
        if p.parent!=HERE:
            rec=p.parent/'dfthc_math.json'
            assert json.loads(rec.read_text())['gate']
            out.extend((p,rec))
            if v['followers']:out.append(p.with_suffix('.constraints.json'))
    assert len(out)==len(set(out)) and all(p.is_file() for p in out)
    return out

def build():
    targets=[HERE/k for k in ('verified_tables.zip','source.zip','SHA256SUMS.txt')]
    if any(p.exists() for p in targets):
        raise FileExistsError('Release files already exist. Use check for verification.')
    delivery=table_files()
    source=[p for p in paths() if p.parent.name=='notices' or
        p.parent==HERE and (p.suffix in ('.py','.cpp','.ps1') or p.name in ('NOTICE','LICENSE','REPRODUCE.md','DEPENDENCIES.json'))]
    for name,paths_to_zip in [('source.zip',source),('verified_tables.zip',delivery)]:
        with zipfile.ZipFile(HERE/name,'x') as archive:
            for p in paths_to_zip:
                entry=zipfile.ZipInfo(p.relative_to(HERE).as_posix(),date_time=(2026,12,27,0,0,0))
                archive.writestr(entry,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    (HERE/'SHA256SUMS.txt').write_text(''.join(f'{v}  {k}\n' for k,v in files().items()),encoding='utf-8')
def verify():
    hashes={line[66:]:line[:64] for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()}
    assert hashes==files()
    with zipfile.ZipFile(HERE/'source.zip') as archive:
        assert archive.testzip() is None
        for p in archive.namelist():
            assert not p.endswith(('.dll','.npy','.npz','.kmb'))
            assert hashlib.sha256(archive.read(p)).hexdigest()==hashes[p]
        print('checked files',len(hashes),'sources',len(archive.namelist()),'source.zip',hashes['source.zip'])
    with zipfile.ZipFile(HERE/'verified_tables.zip') as archive:
        assert archive.testzip() is None
        assert archive.namelist()==[p.relative_to(HERE).as_posix() for p in table_files()]
        for p in archive.namelist():
            assert hashlib.sha256(archive.read(p)).hexdigest()==hashes[p]
        print('checked tables',sum(p.endswith('.npz') for p in archive.namelist()),'verified_tables.zip',hashes['verified_tables.zip'])
if __name__=='__main__':
    if len(sys.argv)==1: build()
    verify()
