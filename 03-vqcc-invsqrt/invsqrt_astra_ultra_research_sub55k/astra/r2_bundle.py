"""Pack Round 2 separately, checking Round 1 integrity and the fresh source snapshot."""
from common import *
import zipfile,tempfile,subprocess
def archive(name,paths):
    with zipfile.ZipFile(name,'w') as z:
        for path in sorted(paths):
            info=zipfile.ZipInfo(path.name,(2026,12,27,0,0,0))
            z.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(name) as z:
        assert not z.testzip()
        for p in paths:assert p.read_bytes()==z.read(p.name)
def main():
    source=[p for p in ROOT.glob('r2_*') if p.suffix in ('.py','.cpp','.ps1')]
    deps=[ROOT/t for t in ('common.py','bkm.py','bkm.cpp','gates.py','digits.py','bound.py','prefix.py',
            'cellsearch.py','cells.json','bkm_more.json','r2_pade.json','r2_prefix.json')]
    ev=[p for p in ROOT.glob('r2_*.json') if p.name!='r2_package.json']
    for p in ev:
        value=json.loads(p.read_text())
        for s,h in value['sources'].items():assert digest(s)==h
    archive('r2_source.zip',source+deps)
    archive('r2_evidence.zip',ev+[ROOT/'ROUND2.md'])
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='r2_check_') as td:
        assert pathlib.Path(td).resolve().parent==ROOT
        with zipfile.ZipFile('r2_source.zip') as z:
            assert all(pathlib.Path(obj.filename).name==obj.filename for obj in z.infolist())
            z.extractall(td)
        def run(*args):
            return subprocess.check_output([sys.executable,'-B',*args],cwd=td,env=os.environ.copy(),text=True)
        for q in ('r2_taper_proof.py','r2_validate.py','r2_branches.py','r2_mixed_math.py'):
            run(q)
            p=pathlib.Path(td)/q.replace('.py','.json')
            a,b=json.loads(p.read_text()),json.loads((ROOT/p.name).read_text())
            for key in set(a)-{'rss_bytes','seconds','sources'}:assert a[key]==b[key],(q,key)
        test='import r2_decoder as d, hashlib; h=hashlib.sha256(d.HEADER.encode()); [h.update(d.text(t).encode()) for _,t in d.pipeline() if t]; print(h.hexdigest(),d.peak())'
        got,rss=run('-c',test).split()
    assert got==json.load(open('r2_replay.json'))['hash']
    assert not list(ROOT.glob('*.km[bx]'))
    summary=dict(archive_sha256=digest('r2_source.zip'),evidence_sha256=digest('r2_evidence.zip'),sources=len(source),
                evidence=len(ev),fresh_hash=got,child_rss=int(rss),fresh_arithmetic_and_certificates=True)
    save('r2_package',summary,['r2_source.zip','r2_evidence.zip','r2_bundle.py','ROUND2.md'])
    allpaths=sorted(source+ev+[ROOT/q for q in ('r2_source.zip','r2_evidence.zip','r2_package.json','ROUND2.md')])
    (ROOT/'r2_SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in allpaths),encoding='ascii')
    print(summary)
if __name__=='__main__':main()
