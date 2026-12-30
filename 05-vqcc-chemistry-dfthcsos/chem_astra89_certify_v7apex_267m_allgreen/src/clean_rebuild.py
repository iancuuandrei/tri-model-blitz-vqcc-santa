# SPDX-License-Identifier: Apache-2.0
"""Astra 89 adaptation of Astra 86. Package the source allowlist and replay it in a fresh temporary directory."""
import argparse,hashlib,io,json,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import runtime89

FILES=("INPUT.sha256","LICENSE","NOTICE","README.md","audit_zip89.py","build.py","clean_rebuild.py",
       "emit.py","follower.py","kmb77.py","leader.cpp","leader.py","planes.cpp","cache89.py",
       "run_wsl_certify89.sh","runtime89.py","schedule.py","table.py","leaders89.py","followers89.py",
       "tune89.py","schedules.json","inputs/B.npz","inputs/A.npz")
def h(data):return hashlib.sha256(data).hexdigest()

def source_bytes(folder):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as ar:
        for name in sorted(FILES):
            item=folder/name
            if name.startswith("inputs/") and not item.exists():item=folder.parent/name
            data=item.read_bytes()
            if not name.endswith(".npz"):assert "\0" not in data.decode("utf8")
            if name.endswith((".py",".cpp",".sh")):assert b"SPDX-License-Identifier: Apache-2.0" in data
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.create_system=0
            info.compress_type=zipfile.ZIP_DEFLATED
            ar.writestr(info,data)
    return buf.getvalue()

def rebuild(source,inp,example,log):
    source,inp,example,log=(p.resolve() for p in (source,inp,example,log))
    log.parent.mkdir(parents=True,exist_ok=True)
    runtime89.restrict(log.parent)
    raw=source.read_bytes()
    with tempfile.TemporaryDirectory(prefix="rebuild89-",dir=log.parent) as tmp:
        tmp=Path(tmp)
        code=tmp/"code"
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert len(z.namelist())==len(FILES) and set(z.namelist())==set(FILES)
            assert z.testzip() is None
            z.extractall(code)
        assert raw==source_bytes(code)
        pin,table_name=(code/"INPUT.sha256").read_text("ascii").split()
        assert h(inp.read_bytes())==pin
        table=code/"inputs"/table_name
        assert h(table.read_bytes())==pin
        assert sorted(p.name for p in tmp.iterdir())==["code"]
        env=os.environ.copy()
        for key in ("PYTHONPATH","PYTHONHOME","ASTRA_NATIVE"):
            env.pop(key,None)
        for key in ("TEMP","TMP","TMPDIR","HOME","XDG_CACHE_HOME"):env[key]=str(tmp)
        args=[sys.executable,"-I","-B","-u","code/build.py","--input","code/inputs/"+table_name,
              "--out","release","--log","build.json"]
        subprocess.run(args,cwd=tmp,env=env,check=True)
        generated=tmp/"release"/"best.zip"
        build=json.loads((tmp/"build.json").read_text("utf8"))
        expected={f"angle_k_{k}.kmb" for k in range(15)}|{"LICENSE","NOTICE","submission.npz"}
        assert {p.name for p in generated.parent.iterdir()}==expected|{"best.zip"}
        hashes={}
        with zipfile.ZipFile(example) as a,zipfile.ZipFile(generated) as b:
            assert a.namelist()==b.namelist() and sorted(a.namelist())==sorted(expected)
            assert a.testzip() is None and b.testzip() is None
            for name in a.namelist():
                assert a.read(name)==b.read(name)==(generated.parent/name).read_bytes()==(example.parent/name).read_bytes(),name
                hashes[name]=dict(reference=h(a.read(name)),rebuild=h(b.read(name)),identical=True)
        assert example.read_bytes()==generated.read_bytes()
        same=h(generated.read_bytes())
        assert build["best_zip_sha256"]==same
        print("Rebuilt",len(hashes),"members and ZIP",same,flush=True)
    assert not tmp.exists()
    result=dict(status="PASS",source_zip_sha256=h(raw),source_members=sorted(FILES),source_zip_self_reproduced=True,
                initial_contents=["code"],input_from_archive=True,input_sha256=pin,isolated_python=True,command=args[1:],
                release_members=len(hashes),byte_identical_members=len(hashes),members=hashes,
                reference_zip_sha256=h(example.read_bytes()),rebuilt_zip_sha256=same,zip_byte_identical=True,
                temporary_directory_removed=True,build=build,driver=runtime89.peak())
    log.write_text(json.dumps(result,indent=2)+"\n","utf8",newline="\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--package",action="store_true",help="Create source.zip from the source allowlist")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--best",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    a=p.parse_args()
    if a.package:
        data=source_bytes(src)
        with a.source.open("xb") as f:f.write(data)
        print("Source",h(data),flush=True)
    rebuild(a.source,a.input,a.best,a.log)
