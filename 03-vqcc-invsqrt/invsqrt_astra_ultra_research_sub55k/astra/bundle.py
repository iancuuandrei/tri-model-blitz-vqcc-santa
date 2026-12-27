"""Bundle the experiment, pin receipts, and rebuild the KMX hash in a fresh source tree."""
from common import *
import subprocess,zipfile,tempfile
def pack(out,paths):
    with zipfile.ZipFile(out,'w') as z:
        for path in sorted(paths):
            info=zipfile.ZipInfo(path.name,(2026,12,27,0,0,0))
            z.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for path in paths:assert z.read(path.name)==path.read_bytes()
def main():
    source=[p for p in ROOT.iterdir() if p.suffix in ('.py','.cpp','.ps1')]
    pack('source.zip',source)
    doc=ROOT/'ROUND1.md'
    assert doc.exists()
    evidence=[p for p in ROOT.iterdir() if p.suffix=='.json' and p.name!='package.json']
    for path in evidence:
        d=json.loads(path.read_text(encoding='utf8'))
        assert d['rss_bytes']<500000000
        for f,h in d['sources'].items():assert digest(f)==h,(f,path)
    pack('evidence.zip',evidence+[doc])
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='hash-rebuild-') as td:
        assert pathlib.Path(td).resolve().parent==ROOT
        with zipfile.ZipFile('source.zip') as z:
            assert all(pathlib.Path(obj.filename).name==obj.filename for obj in z.infolist())
            z.extractall(td)
        script='import hashlib,gates; h=hashlib.sha256(); [h.update(part.encode("ascii")) for part in gates.kmx()]; print(h.hexdigest(),gates.peak())'
        got,rss=subprocess.check_output([sys.executable,'-B','-c',script],cwd=td,env=os.environ.copy(),text=True).split()
    assert int(rss)<500000000
    expected=json.loads((ROOT/'native.json').read_text())['kmx_sha256']
    assert expected==got==json.loads((ROOT/'replay.json').read_text())['kmx_sha256']
    d=dict(source_files=len(source),evidence_json=len(evidence),source_zip=digest('source.zip'),
           evidence_zip=digest('evidence.zip'),rebuilt_kmx_sha256=got,child_rss_bytes=int(rss),successful=True)
    save('package',d,['source.zip','evidence.zip','ROUND1.md','bundle.py'])
    paths=sorted(source+evidence+[doc,ROOT/'package.json',ROOT/'source.zip',ROOT/'evidence.zip'])
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in paths),encoding='ascii')
    print(d)
if __name__=='__main__':main()
