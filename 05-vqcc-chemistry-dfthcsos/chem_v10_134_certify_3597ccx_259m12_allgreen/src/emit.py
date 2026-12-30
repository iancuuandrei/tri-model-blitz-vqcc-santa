# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97) adaptation of Astra 89. All release contents come from the pinned input and source."""
import io,json,os,sys,hashlib,time,zipfile,zlib
from pathlib import Path
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from runtime100 import restrict,peak
from pack import serial,bundle

def emit(src,out,report):
    import numpy as np
    import schedule,table
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError("Use a fresh output directory")
    arrays,err=table.load_table(src)
    words=arrays["angle_words"]
    rows=json.loads((SRC/"schedules.json").read_text("utf8"))
    assert [r["k"] for r in rows]==list(range(15))
    members={"submission.npz":src.read_bytes()}
    digest=hashlib.sha256()
    loaders=[]
    for row in rows:
        k=row["k"]
        name=f"angle_k_{k}.kmb"
        t=time.monotonic()
        raw,stats=schedule.compile_loader(words,row)
        assert stats["sha256"]==row["sha256"]==table.sha256(raw)
        digest.update(raw)
        members[name]=raw
        loaders.append(dict(stats,file=name,elapsed_s=round(time.monotonic()-t,3),resources=peak()))
        print(name,stats["ccx"],stats["sha256"],flush=True)
    with zipfile.ZipFile(io.BytesIO(members["submission.npz"])) as ar,zipfile.ZipFile(src) as orig:
        assert ar.testzip() is None
        assert sorted(ar.namelist())==sorted(orig.namelist()) and len(ar.namelist())==8
        assert all(ar.read(n)==orig.read(n) for n in ar.namelist())
        for key in ("U","W","H2_I","H1_I","Hsym_lower","tree_edges"):
            digest.update(ar.read(key+".npy"))
        members["tree_edges.npy"]=ar.read("tree_edges.npy")
    for n in ("LICENSE","NOTICE"):members[n]=(SRC/n).read_bytes()
    assert table.sha256(members["LICENSE"])=="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert b"Astra 100 (adapted from Astra 97)" in members["NOTICE"] and len(members)==19
    assert table.sha256(words.tobytes())==table.WORDS
    cc=sum(a["ccx"] for a in loaders)
    assert cc==3597 and sum(a["transitions"] for a in loaders)==44190
    assert [r['ccx'] for r in loaders]==[279,270,270,270,225,225,270,225,225,270,176,270,176,270,176]
    assert digest.hexdigest()=="2fe5b14cc22b2f6f7e7dc8afe2dd04cf268dbe0411bd48c641077aef5303eaa0"
    manifest=dict(license="Apache-2.0",format="Kickmix v2",R=11,B=127,C=37,J=5,brot=7,
        addresses=1473,selection=11,angle_word_sha256=table.WORDS,max_U_difference=err,
        source_table_sha256=table.INPUT,unchanged_npy_payloads=8,ccx_per_pass=cc,
        hmr_per_pass=sum(r["hmr"] for r in loaders),ops_per_pass=sum(r["ops"] for r in loaders),
        max_qubits=max(r["qubits"] for r in loaders),transitions=44190,hmr_residual=0,z_pow=0,
        sha256={name:table.sha256(data) for name,data in members.items()},submission_sha256=digest.hexdigest())
    archive=bundle(members.items())
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert z.testzip() is None and list(members)==z.namelist()
        assert all(z.read(n)==data for n,data in members.items())
    for name,data in members.items():(out/name).write_bytes(data)
    (out/"best.zip").write_bytes(archive)
    receipt=dict(status="PASS",manifest=manifest,build_seconds=round(time.monotonic()-start,3),cpu=peak(),
        numpy=np.__version__,python=sys.version,zlib=zlib.ZLIB_RUNTIME_VERSION,submission_sha256=digest.hexdigest(),
        best_zip_sha256=table.sha256(archive),loaders=loaders,member_sha256=manifest["sha256"])
    report.write_bytes(serial(receipt))
    print("Release",cc,receipt["best_zip_sha256"],flush=True)

if __name__=="__main__":
    restrict(os.environ["ASTRA_NATIVE"])
    emit(*map(Path,sys.argv[1:]))
