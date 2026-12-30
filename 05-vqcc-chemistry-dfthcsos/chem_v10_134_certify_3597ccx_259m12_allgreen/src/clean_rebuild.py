# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97) adaptation of Astra 89. Package only named source files, then rebuild in isolation."""
import argparse,hashlib,io,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import runtime100
from pack import bundle,serial
FILES="""INPUT.sha256 LICENSE NOTICE REPRODUCE.md audit_zip134.py b0_131.py gl11_125.py gl11_ops.py native_faults.py build.py cache89.py clean_rebuild.py
columns93.py council96.py emit.py follow100.py follower93.py gates77.py hybrid77.cpp inputs/lower.npz
kmb77.py leader.cpp leader.py official.json pack.py planes.cpp planes89.cpp run_wsl_certify134.sh
runtime100.py schedule.py schedules.json sym85.py table.py""".split()
def h(data):return hashlib.sha256(data).hexdigest()
def source_bytes(folder):
    assert set(FILES)=={p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    items=[]
    for name in sorted(FILES):
        data=(folder/name).read_bytes()
        if not name.endswith(".npz"):assert "\0" not in data.decode("utf8")
        if name.endswith((".py",".cpp",".sh")):assert b"SPDX-License-Identifier: Apache-2.0" in data
        items.append((name,data))
    return bundle(items)

def rebuild(source,example,log):
    source,example,log=(p.resolve() for p in (source,example,log))
    log.parent.mkdir(parents=True,exist_ok=True)
    runtime100.restrict(log.parent)
    raw=source.read_bytes()
    with tempfile.TemporaryDirectory(prefix="rebuild134-",dir=log.parent) as tmp:
        tmp=Path(tmp).resolve()
        assert tmp.parent==log.parent and tmp.name.startswith("rebuild134-")
        code=tmp/"code"
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert len(z.namelist())==len(FILES) and set(z.namelist())==set(FILES)
            assert z.testzip() is None
            z.extractall(code)
        assert raw==source_bytes(code)
        pin,table_name=(code/"INPUT.sha256").read_text("ascii").split()
        assert table_name=="lower.npz"
        assert h((code/"inputs"/table_name).read_bytes())==pin=="f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc"
        assert list(tmp.iterdir())==[code]
        env=os.environ.copy()
        for key in ("PYTHONPATH","PYTHONHOME","ASTRA_NATIVE"):
            env.pop(key,None)
        for key in ("TEMP","TMP","TMPDIR","HOME","XDG_CACHE_HOME"):env[key]=str(tmp)
        args=[sys.executable,"-I","-B","-u","code/build.py","--out","release","--log","build.json"]
        subprocess.run(args,cwd=tmp,env=env,check=True)
        generated=tmp/"release"/"best.zip"
        build=json.loads((tmp/"build.json").read_text("utf8"))
        payload=[f"angle_k_{k}.kmb" for k in range(15)]+["submission.npz","tree_edges.npy"]
        expected=set(payload)|{"LICENSE","NOTICE"}
        assert {p.name for p in generated.parent.iterdir()}==expected|{"best.zip"}
        assert {p.name for p in example.parent.iterdir()}==expected|{"best.zip"}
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
        hashes["best.zip"]=dict(reference=h(example.read_bytes()),rebuild=same,identical=True)
        assert raw==source_bytes(code)
        print("Rebuilt",len(payload)+1,"required artifacts and both notices",same,flush=True)
    assert not tmp.exists()
    result=dict(status="PASS",source_zip_sha256=h(raw),source_members=sorted(FILES),source_zip_self_reproduced=True,
        initial_contents=["code"],input_from_archive=True,input_sha256=pin,isolated_python=True,command=args[1:],
        release_members=len(expected),byte_identical_members=len(expected),members=hashes,
        required_artifacts=payload+["best.zip"],byte_identical_required_artifacts=len(payload)+1,
        reference_zip_sha256=h(example.read_bytes()),rebuilt_zip_sha256=same,zip_byte_identical=True,
        temporary_directory_removed=True,build=build,driver=runtime100.peak())
    log.write_bytes(serial(result))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--package",action="store_true",help="Create source.zip from the source allowlist")
    p.add_argument("--best",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    a=p.parse_args()
    if a.package:
        data=source_bytes(src)
        with a.source.open("xb") as f:f.write(data)
        print("Source",h(data),flush=True)
    rebuild(a.source,a.best,a.log)
