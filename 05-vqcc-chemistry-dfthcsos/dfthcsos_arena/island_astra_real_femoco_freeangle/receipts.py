# SPDX-License-Identifier: Apache-2.0
"""Assemble receipts only from successful official command-line summaries."""
from pathlib import Path
import hashlib,json,os,zipfile
import numpy as np

def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8-sig"))

def package_verified(folder,manifest):
    """Portable benchmark directory, with deterministic metadata and readback."""
    path=Path("dfthcsos_verified.zip")
    with zipfile.ZipFile(path,"w") as archive:
        for name in manifest:
            info=zipfile.ZipInfo("dfthcsos/"+name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100644<<16
            archive.writestr(info,(Path(folder)/name).read_bytes())
    with zipfile.ZipFile(path,"r") as archive:
        assert len(archive.namelist())==len(manifest)
        for name,digest in manifest.items():
            assert hashlib.sha256(archive.read("dfthcsos/"+name)).hexdigest()==digest
    return dict(name=path.name,sha256=sha(path),size=path.stat().st_size,
                directory=folder,files=len(manifest))

def verify_receipt(folder,log):
    root=Path(folder)
    official=read(log)
    assert official["status"]=="PASS"
    files=[root/f"angle_k_{i}.kmb" for i in range(official["num_circuits"])]
    assert set(root.glob("angle_k_*"))==set(files)
    h=hashlib.sha256()
    for path in files:
        h.update(path.read_bytes())
    with zipfile.ZipFile(root/"submission.npz") as bundle:
        for key in ("U","W","H2_I","H1_I","Hsym_lower","tree_edges"):
            h.update(bundle.read(key+".npy"))
    assert h.hexdigest()==official["submission_sha256"]
    with np.load(root/"submission.npz",allow_pickle=False) as data:
        shape=data["W"].shape
    assert official["resources"]["angles_qubits"]<=128
    assert official["verified_shots"]==(76+shape[0]*shape[1])*64
    score=official["lambda_eff"]*official["toffoli_count"]*official["num_qubits"]
    assert abs(score-official["score"])<1.e-5
    return dict(official=official,shape=list(shape),Z_POW=0,
                files_sha256={f.name:sha(f) for f in files+[root/"submission.npz"]},
                canonical_sha256=h.hexdigest(),official_output_sha256=sha(log))

def receipt(name,folder,log,planned,audit,baseline):
    obj=verify_receipt(folder,log)
    summary=obj["official"]
    cost=summary["resources"]
    expected=read(planned)
    checked=read(audit)
    circuits=read(folder+"_circuits.json")
    assert len(circuits)==summary["num_circuits"]
    assert all(c["num_qubits"]<=128 and c["histogram"].get("Z_POW",0)==0 for c in circuits)
    assert all(c["num_qubits"]==p["Q"] and c["max_magic"]==p["CCX"] for c,p in zip(circuits,checked["circuits"],strict=True))
    assert 2*sum(c["max_magic"] for c in circuits)==cost["angles_toffoli"]
    assert sum(c["num_instructions"] for c in circuits)==summary["num_ops"]
    for i,c in enumerate(circuits):
        assert c["batch"]==i
        c["k"]=i
    assert abs(summary["score"]/expected["score"]-1)<1.e-8
    for field in ("error_1","error_2","lambda_eff","Lambda","E_gap"):
        assert abs(summary["metrics"][field]-expected[field])<1.e-8
    obj.update(name=name,circuits=circuits,independent_audit=checked,planning=expected,
               speedup=baseline["score"]/summary["score"],
               reduction_percent=100*(1-summary["score"]/baseline["score"]))
    return obj

def main():
    ver=Path(os.environ["VERIFY"]).parent
    sample=verify_receipt(os.environ["SAMPLE"],"baseline.json")
    baseline=sample["official"]
    variants=[]
    for args in (("folded_pair","submission","verified.json","selected.json","candidate_audit.json"),
                 ("folded_quartet","submission_quad","verified_quad.json","quartet.json","quartet_audit.json")):
        if Path(args[2]).is_file() and Path(args[2]).stat().st_size:
            variants.append(receipt(*args,baseline))
    if Path("verified_compact.json").is_file() and Path("verified_compact.json").stat().st_size:
        variants.append(receipt("compact_quartet","submission_compact","verified_compact.json",
                                "quartet_compact.json","quartet_compact_audit.json",baseline))
    best=min(variants,key=lambda v:v["official"]["score"])
    folder={"folded_pair":"submission","folded_quartet":"submission_quad",
            "compact_quartet":"submission_compact"}[best["name"]]
    archive=package_verified(folder,best["files_sha256"])
    official=[ver/"verify.py",ver/"SCORING_README.md",ver/"FeMoCo76o113e.fixed_shifts.npz",ver/"FeMoCo76o113e.fcidump"]
    official+=sorted((ver/"scoreinfra").glob("*.py"))
    artifacts={str(p.relative_to(ver)).replace(chr(92),"/"):sha(p) for p in official}
    artifacts["kickmix.so"]=sha(Path(os.environ["OFFICIAL"])/"kickmix"/"kickmix.so")
    results=dict(benchmark="dfthcsos",system="FeMoCo76o113e",license_generator="Apache-2.0",
                 source="Google competition archive, unmodified verifier, default salt and 64 shots per address",
                 official_inputs_sha256=artifacts,baseline=sample,designs=variants,
                 best=best["name"],archive=archive,status=best["official"]["status"],score=best["official"]["score"],
                 submission_sha256=best["canonical_sha256"],speedup=best["speedup"],
                 Q_max=best["official"]["resources"]["angles_qubits"],Z_POW=0,metrics=best["official"]["metrics"],
                 diagnostics=read("analysis.json"),octet=read("octet.json"),
                 generator_sha256={p.name:sha(p) for p in sorted(Path(".").glob("*.py"))+[Path("train.ps1"),Path("island.sh")]})
    Path("results_real_femoco_freeangle.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    from report import render
    render()
    print("Verified",results["best"],results["score"],results["speedup"],results["submission_sha256"])
if __name__=="__main__":
    main()
