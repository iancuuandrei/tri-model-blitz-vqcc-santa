# SPDX-License-Identifier: Apache-2.0
"""Bundle the CPU handoff without binaries, raw integrals or private process logs."""
from lab import *
import zipfile,ast,csv,io
def package():
    for path in [*HERE.glob("*.py"),*HERE.glob("ref71/*.py")]:
        ast.parse(path.read_text(encoding="utf-8-sig"))
    assert json.loads(Path("replay/rebuild.json").read_text())["byte_identical"]
    included=set()
    for pat in ['*.py','*.md','*.npz','m24.npy','*.cpp','*.json','*.csv','comparison.html','LICENSE','NOTICE','notices/*','ref71/*.cpp','ref71/*.py',
              'm24/*.csv','m24/*.json','m24/*.npz','replay/*.json']:
        included.update(p for p in Path('.').glob(pat) if p.is_file())
    for line in csv.DictReader(Path("releases.csv").read_text().splitlines()):
        f=Path(line["name"]+".npz")
        assert sha(f)==line["sha256"]
        assert json.loads(f.with_suffix('.schedule71.json').read_text())['CCX']==int(line["sched71"])
        assert json.loads(f.with_suffix('.official.json').read_text())['passed']
    for row in csv.DictReader(Path('m24/curve.csv').read_text().splitlines()):
        assert sha(Path('m24')/(row['tag']+'.npz'))==row['sha256']
    entries={p.as_posix():sha(p) for p in sorted(included)}
    manifest=''.join(v+'  '+k+'\n' for k,v in entries.items())
    Path('SHA256SUMS.txt').write_bytes(manifest.encode())
    out='Astra72_handoff.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in [*entries,'SHA256SUMS.txt']:
            zi=zipfile.ZipInfo(name,date_time=(2026,12,27,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(zi,Path(name).read_bytes())
    with zipfile.ZipFile(out) as z:
        assert len(set(z.namelist()))==len(entries)+1
        for name,d in entries.items(): assert hashlib.sha256(z.read(name)).hexdigest()==d
    Path(out+'.sha256').write_bytes((sha(out)+'  '+out+'\n').encode())
    print(out,sha(out),len(entries),Path(out).stat().st_size,stats())
if __name__=="__main__":package()