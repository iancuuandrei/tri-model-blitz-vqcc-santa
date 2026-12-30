# SPDX-License-Identifier: Apache-2.0
"""Independent integrity and consistency checks for the Astra 97 certification directory."""
import csv,hashlib,io,json,math,os,re,sys,zipfile
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REL,LOG,SRC=(ROOT/n for n in ("release","verify_logs","src"))
AWS="c1a6db1538ac29f8d702949f8a65482da3418a24686ea47f106f17680b836bd7"
NPS="2de22fd7c36f589ce0089cb281d524e3748f84c6a102ab9ef8026119c13a98e6"
VFY="0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
LIC="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
def read(path):return json.loads(Path(path).read_text("utf8"))
def report(name):return read(LOG/(name+".json"))
def h(data):return hashlib.sha256(data).hexdigest()
def digest(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(path,text):path.write_text(text.rstrip()+"\n",encoding="utf-8",newline="\n")
def doc(path,d):write(path,json.dumps(d,indent=2,sort_keys=True,allow_nan=False))
def files(root):return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
def utc_stamp(row,attr):
    val=row[attr]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z",val)
    return val
def validate(upstream=False):
    if not __debug__:raise RuntimeError("Enable Python assertions")
    prov=report("provenance")
    origin=report("lineage")
    ref=prov["reference89"]
    result=report("summary")
    sched=read(SRC/"schedules.json")
    pre=report("preflight")
    build=report("build")
    rebuild=report("clean_rebuild")
    audit=report("independent_zip_audit")
    assert result["status"]==origin["status"]==build["status"]==audit["status"]==rebuild["status"]==pre["status"]=="PASS"
    assert result["ccx_per_pass"]==pre["ccx"]==audit["total_ccx"]==build["manifest"]["ccx_per_pass"]==3668
    assert result["ccx_savings_vs_89"]==149 and result["ccx_savings_vs_96"]==7
    assert result["per_loader"]==[281,270,270,270,237,237,270,237,237,270,183,270,183,270,183]
    assert pre["word_sha256"]==prov["angle_word_sha256"]==result["angle_word_sha256"]==audit["post_sign_sha256"]==AWS
    assert result["max_U_difference"]==build["manifest"]["max_U_difference"]==audit["max_U_difference"]==0
    assert digest(SRC/"inputs/B2close.npz")==prov["input_sha256"]==result["input_sha256"]==NPS
    assert audit["unchanged_npy_payloads"]==8 and audit["max_scalar_trig_roundoff"]<1e-13
    assert audit["forward"]==audit["reverse"]==22095 and audit["transitions_verified_exact"]==44190
    assert audit["mutations_rejected"]==audit["mutations_total"]==315 and audit["extra_tail_faults_rejected"]==30
    assert audit["scratch_leaks"]==audit["phase_residuals"]==audit["total_z_pow"]==audit["selection_errors"]==audit["word_errors"]==0
    assert audit["max_qubits"]<=128 and audit["max_wire_bit_id"]<699050
    assert digest(REL/"LICENSE")==digest(SRC/"LICENSE")==LIC and digest(REL/"NOTICE")==digest(SRC/"NOTICE")
    assert len(sched)==len(pre["loaders"])==len(audit["per_loader"])==len(build["loaders"])==15
    for i,(r,p,a,b) in enumerate(zip(sched,pre["loaders"],audit["per_loader"],build["loaders"])):
        assert r==p["schedule"] and r["k"]==i==a["k"]==b["k"]
        assert r["ccx"]==a["ccx"]==b["ccx"]==b["low"]+b["high"]+b["writes"]==result["per_loader"][i]
        assert a["gates"]==b["ops"] and a["hmr"]==b["hmr"] and a["nq"]==b["qubits"]
        assert digest(REL/f"angle_k_{i}.kmb")==r["sha256"]==a["sha256"]==b["sha256"]
        assert a["mutations_rejected"]==len(a["details"])==21 and all(d["detected"] for d in a["details"])
        assert r["ccx"]<=p["baseline"]
    assert sum(p["baseline"] for p in pre["loaders"])==3675
    assert result["best_zip_sha256"]==digest(REL/"best.zip")==build["best_zip_sha256"]==rebuild["rebuilt_zip_sha256"]==audit["zip_sha256"]
    assert result["source_zip_sha256"]==digest(ROOT/"source.zip")==rebuild["source_zip_sha256"]
    assert rebuild["temporary_directory_removed"] and rebuild["zip_byte_identical"] and rebuild["source_zip_self_reproduced"]
    assert rebuild["byte_identical_members"]==19 and rebuild["byte_identical_required_artifacts"]==18
    assert len(rebuild["required_artifacts"])==18 and len(rebuild["members"])==20
    assert rebuild["build"]["manifest"]==build["manifest"]
    assert set(audit["member_sha256"])==set(files(REL))-{"best.zip"}
    assert set(files(REL))==set(rebuild["members"])
    with zipfile.ZipFile(REL/"best.zip") as z,zipfile.ZipFile(ROOT/"source.zip") as src:
        assert z.testzip() is None and src.testzip() is None
        assert sorted(z.namelist())==sorted(audit["member_sha256"]) and len(z.namelist())==19
        assert sorted(src.namelist())==files(SRC)==rebuild["source_members"]
        assert all(src.read(n)==(SRC/n).read_bytes() for n in src.namelist())
        assert not any(n.lower().endswith((".kmb",".dll",".so",".exe",".pyc",".gz")) for n in src.namelist())
        assert [n for n in src.namelist() if n.endswith(".npz")]==["inputs/B2close.npz"]
        for n in src.namelist():
            if n.endswith((".py",".cpp",".sh")):assert b"SPDX-License-Identifier: Apache-2.0" in src.read(n)
        for n,entry in rebuild["members"].items():
            assert entry["identical"] and entry["reference"]==entry["rebuild"]==digest(REL/n)
            if n!="best.zip":assert z.read(n)==(REL/n).read_bytes() and h(z.read(n))==audit["member_sha256"][n]
        with zipfile.ZipFile(io.BytesIO(src.read("inputs/B2close.npz"))) as initial,zipfile.ZipFile(io.BytesIO(z.read("submission.npz"))) as npz:
            assert sorted(initial.namelist())==sorted(npz.namelist()) and len(npz.namelist())==8
            assert all(initial.read(n)==npz.read(n) for n in npz.namelist())
            assert z.read("tree_edges.npy")==npz.read("tree_edges.npy")
            digest_full=hashlib.sha256()
            for i in range(15):digest_full.update(z.read(f"angle_k_{i}.kmb"))
            for k in ("U","W","H2_I","H1_I","Hsym_lower","tree_edges"):digest_full.update(npz.read(k+".npy"))
            assert digest_full.hexdigest()==audit["submission_sha256"]==build["submission_sha256"]==result["submission_sha256"]
    assert digest(LOG/"before.sha256")==digest(LOG/"after.sha256")==result["before_sha256"]==result["after_sha256"]
    assert digest(LOG/"verifier_before.sha256")==digest(LOG/"verifier_after.sha256")
    lines=[line.split("  ",1) for line in (LOG/"before.sha256").read_text().splitlines()]
    assert len(lines)==29 and lines[0][0]==VFY==result["verifier_sha256_before"]==result["verifier_sha256_after"]
    assert {name.split("/dfthcsos/")[1]:v for v,name in lines if name.startswith("/")}==read(SRC/"official.json")==prov["official"]
    assert {name:v for v,name in lines if not name.startswith("/")}=={name:digest(REL/name) for name in files(REL)}
    if upstream:
        for record in (prov,origin):
            for name,v in record["external_sha256_relative_to_sota_strike"].items():
                assert digest(ROOT.parent/name)==v,name
        for name,v in prov["official"].items():
            assert digest(ROOT.parent.parent/"data/official/verifiers/dfthcsos"/name)==v
    affinity=(LOG/"affinity.txt").read_text()
    for pair in ("CUDA_VISIBLE_DEVICES=-1","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1","NUMEXPR_NUM_THREADS=1","virtual_memory_kib=3145728","rss_limit_kib=983040"):
        assert pair in affinity.splitlines()
    assert re.search(r"Cpus_allowed_list:\s+0-1\b",affinity)
    records=list(csv.DictReader((LOG/"serial.tsv").read_text().splitlines(),delimiter="\t"))
    assert [r["salt"] for r in records]==["","allgreen97-A","allgreen97-B"]
    assert len(records)==len(result["runs"])==3
    previous=""
    seeds=set()
    for i,(run,line) in enumerate(zip(result["runs"],records)):
        tag=f"salt{i}"
        assert line["tag"]==run["tag"]==tag and run["salt"]==line["salt"]
        assert previous<utc_stamp(line,"started_utc")<utc_stamp(line,"finished_utc")
        previous=line["finished_utc"]
        assert all(str(run[key])==val for key,val in line.items())
        data=report(tag)
        assert data==report("salt0") and data["status"]=="PASS" and int(line["exit_code"])==0 and "error" not in data
        assert data["verified_shots"]==run["verified_shots"]==94272
        assert data["num_circuits"]==15 and data["num_qubits"]==405 and data["num_ops"]==audit["total_gates"]
        assert data["resources"]["angles_toffoli_per_pass"]==3668 and data["resources"]["angles_qubits"]==audit["max_qubits"]
        assert data["score"]==result["score"]==data["lambda_eff"]*data["toffoli_count"]*405<=262081106
        assert data["toffoli_count"]==result["walk_toffoli"]==6439+2*3668
        assert data["submission_sha256"]==result["submission_sha256"]
        assert data["metrics"]==result["metrics"]
        for key,val in data["metrics"].items():
            assert math.isclose(val,prov["receipt96"]["official"][key],rel_tol=0,abs_tol=1e-9),(key,val)
        assert digest(LOG/(tag+".json"))==run["json_sha256"]==digest(LOG/"salt0.json")
        time_path=LOG/(tag+".time.txt")
        assert digest(time_path)==run["time_log_sha256"]
        txt=time_path.read_text()
        assert "Exit status: 0" in txt and '--salt '+line["salt"]+'"' in txt and "--seed" not in txt
        assert run["rss_kib"]==int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",txt)[1])<=983040
        seed=data["submission_sha256"]
        if line["salt"]:seed=h((seed+line["salt"]).encode("utf-8"))
        assert seed==run["seed_hex"]
        seeds.add(seed)
    assert len(seeds)==3 and result["verified_shots"]==282816 and result["reported_errors"]==0
    assert result["peak_rss_kib"]==max(r["rss_kib"] for r in result["runs"])<=983040
    assert Decimal(str(ref["score"]))-Decimal(str(result["score"]))==Decimal(result["score_savings_vs_89"])
    assert sorted(ROOT.rglob("*.kmb"))==sorted(REL.glob("*.kmb")) and len(list(REL.glob("*.kmb")))==15
    assert not list(LOG.glob("rebuild97-*")) and not list(ROOT.glob("native97-*")) and not (LOG/".serial97").exists()
    print("3/3 PASS",result["score"],result["ccx_per_pass"],result["peak_rss_kib"],result["best_zip_sha256"])
    return result

def sums(create=False):
    index=ROOT/"SHA256SUMS.txt"
    paths=[n for n in files(ROOT) if n!="SHA256SUMS.txt"]
    if create:write(index,"\n".join(f"{digest(ROOT/n)}  {n}" for n in paths))
    contents=index.read_text("utf8").splitlines()
    assert len(contents)==len(paths)
    for n,line in zip(paths,contents):assert line==f"{digest(ROOT/n)}  {n}",n
    print(len(paths),"file hashes match")
if __name__=="__main__":
    validate("--upstream" in sys.argv)
    if "--index" in sys.argv or "--check" in sys.argv:sums("--index" in sys.argv)
