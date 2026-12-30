# SPDX-License-Identifier: Apache-2.0
"""Astra 89 adaptation of Astra 86. Create all 18 files and the deterministic Google-compatible release ZIP."""
from pathlib import Path
import sys,os,io,zipfile,json,hashlib,time
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from runtime89 import restrict,peak

def serial(d):
    return (json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()

def bundle(items,compressed=True):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for name,data in items:
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
            info.create_system=0
            z.writestr(info,data)
    return buf.getvalue()

def npz(arrays):
    import numpy as np
    members=[]
    for name in sorted(arrays):
        buf=io.BytesIO()
        a=np.asarray(arrays[name])
        a=np.asarray(a,dtype=a.dtype.newbyteorder("<"),order="C")
        assert not a.dtype.hasobject and (a.dtype.kind!="f" or np.isfinite(a).all())
        np.save(buf,a,allow_pickle=False)
        members.append((name+".npy",buf.getvalue()))
    return bundle(members,False)

def emit(src,out,report):
    import numpy as np
    import schedule,kmb77,table
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError("Use an empty output directory")
    assert table.sha256(src.read_bytes())==table.PINS["B"][0]
    arrays,err=table.load_table(src)
    words=arrays["angle_words"]
    members={"submission.npz":npz(arrays)}
    costs=[]
    digest=hashlib.sha256()
    rows=[]
    for k in range(15):
        name=f"angle_k_{k}.kmb"
        t=time.monotonic()
        solved=schedule.solve(words,k)
        raw,stats=schedule.emit(words,k,solved)
        v=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,*table.ends(words,k),False)
        assert v["ccx"]==stats["ccx"]==stats["W"]+stats["hi"]+stats["lo"]
        assert v["nq"]<=128 and v["max_id"]<699050 and v["z_pow"]==0
        assert kmb77.encode_kmb(kmb77.decode_kmb(raw)[2])==raw
        assert table.sha256(raw)==schedule.ENTRIES[k]["sha256"], (k,table.sha256(raw))
        members[name]=raw
        digest.update(raw)
        cost=dict(k=k,file=name,method=stats["mode"],ccx=v["ccx"],low=stats["lo"],
                  high=stats["hi"],writes=stats["W"],hmr=v["hmr"],qubits=v["nq"],ops=v["ops"])
        costs.append(cost)
        row=dict(**cost,elapsed_s=round(time.monotonic()-t,3),sha256=table.sha256(raw),resources=peak())
        rows.append(row)
        print(k,row["ccx"],row["sha256"],row["elapsed_s"],flush=True)
    with zipfile.ZipFile(io.BytesIO(members["submission.npz"])) as ar:
        for key in ("U","W","H2_I","H1_I","Hsym_lower","tree_edges"):
            digest.update(ar.read(key+".npy"))
    members["LICENSE"]=(SRC/"LICENSE").read_bytes()
    members["NOTICE"]=(SRC/"NOTICE").read_bytes()
    cc=sum(c["ccx"] for c in costs)
    assert cc<=3870
    manifest=dict(license="Apache-2.0",format="Kickmix v2",R=11,B=127,C=37,J=5,brot=7,
         addresses=1473,selection=11,sign_bank=16,post_sign_sha256=table.PINS["B"][1],
         source_table_sha256=table.sha256(src.read_bytes()),ccx_per_pass=cc,
         hmr_per_pass=sum(r["hmr"] for r in costs),ops_per_pass=sum(r["ops"] for r in costs),
         loaders=costs,sha256={name:table.sha256(data) for name,data in members.items()},
         submission_sha256=digest.hexdigest())
    assert len(members["NOTICE"])>500 and table.sha256(members["LICENSE"])=="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert len(members)==18
    for name,data in members.items():(out/name).write_bytes(data)
    archive=bundle(members.items())
    (out/"best.zip").write_bytes(archive)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert z.testzip() is None and len(z.namelist())==18
        assert all(z.read(n)==d for n,d in members.items())
    receipt=dict(manifest=manifest,build_seconds=round(time.monotonic()-start,3),cpu=peak(),numpy=np.__version__,python=sys.version,
        sign_equivalence_max_error=err,post_sign_sha256=table.PINS["B"][1],
        submission_sha256=digest.hexdigest(),best_zip_sha256=table.sha256(archive),loaders=rows,
        member_sha256={name:table.sha256(data) for name,data in members.items()})
    report.write_bytes(serial(receipt))
    print("Release",cc,receipt["best_zip_sha256"],receipt["cpu"],flush=True)

if __name__=="__main__":
    restrict(os.environ["ASTRA_NATIVE"])
    emit(*map(Path,sys.argv[1:]))
