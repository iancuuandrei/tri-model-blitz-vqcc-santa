# SPDX-License-Identifier: Apache-2.0
"""Package local source inputs and independently rebuild from the resulting zip."""
from pathlib import Path
import hashlib, json, zipfile, subprocess, sys, os, tempfile, statistics
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def members():
    # The two unmodified exploratory launchers refer to the previous study's
    # alternate Q35 target and are not dependencies here.
    for p in ROOT.glob("*.py"):
        if p.name not in ("covers.py","cold.py"):
            yield p
    for name in ("NOTICE","LICENSE","README.md","METHOD.md","check.sh","reproduce.ps1","official.sh"):
        yield ROOT/name
    for sub in ("LICENSES","vendor"):
        for p in (ROOT/sub).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                yield p
    for p in (ROOT/"analysis").glob("*.json"):
        yield p

def store(path,paths):
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(set(paths)):
            item=zipfile.ZipInfo(p.relative_to(ROOT).as_posix(),(2026,12,26,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            item.external_attr=0o644<<16
            z.writestr(item,p.read_bytes())
    with zipfile.ZipFile(path) as z:
        assert not z.testzip()
    Path(str(path)+".sha256").write_text(sha(path)+"  "+path.name+"\n")
    print(path,sha(path),path.stat().st_size,flush=True)

def validate_receipts():
    out=ROOT/'output'
    d=out/'official'
    if not (d/'summary.json').is_file():
        return
    read=lambda f:json.loads(f.read_bytes())
    report=read(d/'summary.json')
    binary=sha(out/'invsqrt.kmb')
    assert binary==report['circuit_sha256']==sha(ROOT/'rebuild/invsqrt.kmb')
    assert report['complete'] and len(report['results'])==3
    assert len({r['salt'] for r in report['results']})==3
    for i,r in enumerate(report['results']):
        meta=read(d/f'command_{i}.json')
        assert meta['returncode']==0 and meta['salt']==r['salt']
        assert {'salt':r['salt'],**read(d/f'verify_{i}.json')}==r
        assert r['status']=='PASS' and r['verified_shots']==3_133_452*64
        assert meta['circuit_sha256']==r['circuit_sha256']==binary
        for flag,expected in [('--n-p','10'),('--shots-per-x','64'),('--max-workers','2'),('--salt',r['salt'])]:
            assert meta['cmd'][meta['cmd'].index(flag)+1]==expected
    assert report['total_shots']==601622784
    assert statistics.mean(r['score'] for r in report['results'])==report['score_mean']
    assert not report['beats_48000'] and not report['beats_55000']
    print('Official receipts verified',report['score_mean'],report['total_shots'],flush=True)

def main():
    validate_receipts()
    source=ROOT/"source.zip"
    store(source,list(members()))
    local=ROOT/"tmp"
    local.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    out=ROOT/"output"
    with tempfile.TemporaryDirectory(dir=local) as d:
        folder=Path(d)
        with zipfile.ZipFile(source) as z:
            assert not any(n.endswith((".kmx",".kmb")) for n in z.namelist())
            z.extractall(folder)
        subprocess.run([sys.executable,"-B","build.py","--skip-sample"],cwd=folder,env=env,check=True)
        for f in ("parent.kmx","invsqrt.kmx"):
            assert sha(folder/"output"/f)==sha(out/f)
        subprocess.run(["wsl.exe","--exec","/bin/bash","check.sh","output"],cwd=folder,env=env,check=True)
        assert sha(folder/"output/invsqrt.kmb")==sha(out/"invsqrt.kmb")
        stats=dict(archive=sha(source),sha256=sha(out/"invsqrt.kmb"),kmx=sha(out/"invsqrt.kmx"),
                   extracted_build_matches=True)
        (out/"isolated_rebuild.json").write_text(json.dumps(stats,indent=2)+"\n")
    items=[source,ROOT/"source.zip.sha256",ROOT/"README.md",ROOT/"METHOD.md",ROOT/"NOTICE",ROOT/"LICENSE"]
    items+=[p for p in (ROOT/"analysis").glob("*.kmx")]
    items+=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".log",".json",".kmx",".kmb",".stderr")]
    store(ROOT/"evidence.zip",items)

if __name__=="__main__":
    main()
