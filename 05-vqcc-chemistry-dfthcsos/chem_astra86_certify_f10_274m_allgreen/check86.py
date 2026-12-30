# SPDX-License-Identifier: Apache-2.0
"""Cross-check a complete evidence directory in place. Run from the workspace."""
import sys,os,zipfile,io,json,hashlib,csv,re
from decimal import Decimal
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0,str(HERE/"src"))
from runtime86 import restrict,peak
log=Path("verify_logs")
release=Path("release")
restrict(log)
def read(p):return json.loads(Path(p).read_text("utf8"))
def save(name,v):(log/name).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n","utf8",newline="\n")
def h(data):return hashlib.sha256(data).hexdigest()
def sha(p):return h(Path(p).read_bytes())
def files():
    p=read(log/"provenance.json")
    b=read(log/"build.json")
    a=read(log/"independent_zip_audit.json")
    m=read(release/"manifest.json")
    assert a["status"]=="PASS" and a["stdlib_only"] and a["loaders_checked"]==15
    assert a["total_ccx"]==m["ccx_per_pass"]==3996
    assert a["total_gates"]==m["ops_per_pass"]==787964 and a["total_hmr"]==1806
    assert a["forward"]==a["reverse"]==22095 and a["transitions_verified_exact"]==44190
    assert a["mutations_rejected"]==a["mutations_total"]==315 and a["extra_tail_faults_rejected"]==30
    assert all(a[k]==0 for k in ("scratch_leaks","phase_residuals","selection_errors","word_errors","total_z_pow"))
    assert a["max_qubits"]<=128 and a["max_wire_bit_id"]<699050
    assert sha(release/"best.zip")==a["zip_sha256"]==b["best_zip_sha256"]
    assert a["post_sign_sha256"]==m["post_sign_sha256"]==b["post_sign_sha256"]==p["post_sign_sha256"]
    assert a["submission_sha256"]==b["submission_sha256"]==m["submission_sha256"]
    with zipfile.ZipFile(release/"best.zip") as z:
        assert len(z.namelist())==18 and z.testzip() is None
        for n in z.namelist():
            assert z.read(n)==(release/n).read_bytes() and h(z.read(n))==b["member_sha256"][n]
            if n in p["reference_bytes"]:assert h(z.read(n))==p["reference_bytes"][n]
        assert len(p["reference_bytes"])==16 and set(p["reference_bytes"])==set(z.namelist())-{"manifest.json","LICENSE"}
    with zipfile.ZipFile("source.zip") as z:
        assert z.testzip() is None and len(z.namelist())==17
        for n in z.namelist():
            assert z.read(n)==(Path("src")/n).read_bytes() and "\0" not in z.read(n).decode("utf8")
            assert Path(n).suffix in (".py",".sh",".md",".cpp",".sha256") or n=="LICENSE"
    return p,b,a,m

def preflight():
    import numpy as np,kmb77
    p,b,a,m=files()
    data=Path("inputs/submission_11_127_37_f10_sweep10.npz")
    assert sha(data)==p["sha256"]["#78"][data.name]==a["source_table_sha256"]
    results=[]
    with zipfile.ZipFile(release/"best.zip") as z,np.load(data,allow_pickle=False) as orig,np.load(io.BytesIO(z.read("submission.npz")),allow_pickle=False) as sub:
        u,v=sub["U"],orig["U"]
        signed=float(np.minimum(np.max(abs(u-v),axis=-1),np.max(abs(u+v),axis=-1)).max())
        assert signed<1e-13
        aw=sub["angle_words"]
        assert h(aw.tobytes())==p["post_sign_sha256"]
        assert all(np.isfinite(sub[n]).all() and sub[n].dtype.str==a["dtypes"][n] for n in sub.files)
        for k in range(15):
            raw=z.read(f"angle_k_{k}.kmb")
            dest=aw[:,k*5:k*5+5]
            prev=aw[:,k*5-5:k*5] if k else np.zeros_like(dest)
            row=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,prev,dest,True,seed=8400+k)
            assert row["sha256"]==a["per_loader"][k]["sha256"] and row["ccx"]==m["loaders"][k]["ccx"]
            assert row["mutations_rejected"]==row["mutations_total"]==21
            results.append(dict(k=k,seed=8400+k,**row))
    f=dict(status="PASS",zip_sha256=a["zip_sha256"],submission_sha256=a["submission_sha256"],
        matched_Astra84_members=len(p["reference_bytes"]),published_U_max_sign_aligned_difference=signed,
        suite="Astra 84 seeds, Neon 77 encoder and symbolic simulator",mutations_rejected=sum(r["mutations_rejected"] for r in results),
        forward_reverse_transitions=1473*2*len(results),resources=peak(),loaders=results)
    save("reference_replay.json",f)
    print("Preflight passed",signed,f["mutations_rejected"],f["resources"])

def conclude():
    p,b,a,m=files()
    check=read(log/"reference_replay.json")
    assert check["status"]=="PASS" and check["zip_sha256"]==a["zip_sha256"] and check["mutations_rejected"]==315
    c=read(log/"clean_rebuild.json")
    assert c["status"]=="PASS" and c["source_zip_sha256"]==sha("source.zip")
    assert c["zip_byte_identical"] and c["temporary_directory_removed"] and c["source_zip_self_reproduced"]
    assert c["rebuilt_zip_sha256"]==c["reference_zip_sha256"]==a["zip_sha256"]
    assert c["release_members"]==c["byte_identical_members"]==18
    for name,row in c["members"].items():
        assert row["reference"]==row["rebuild"]==b["member_sha256"][name]
    for prefix in ("","verifier_"):
        assert (log/(prefix+"before.sha256")).read_bytes()==(log/(prefix+"after.sha256")).read_bytes()
    checks=(log/"before.sha256").read_text().splitlines()
    assert len(checks)==26
    for line in checks:
        digest,name=line.split("  ",1)
        if name.startswith("/"):
            assert digest==p["sha256"]["Google"][name.split("/dfthcsos/")[-1]]
        else:assert sha(release/name)==digest
    assert (log/"verifier_after.sha256").read_text().split()[0]==p["sha256"]["Google"]["verify.py"]
    affinity=(log/"affinity.txt").read_text()
    for flag in ("wrapper_threads=2","virtual_memory_kib=3145728","CUDA_VISIBLE_DEVICES=",
                 "OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","NUMEXPR_NUM_THREADS=1","PYTHONDONTWRITEBYTECODE=1"):
        assert flag in affinity.splitlines()
    assert re.search(r"Cpus_allowed_list:\s*0-1\b",affinity)
    with (log/"serial.tsv").open() as f:series=list(csv.DictReader(f,delimiter="\t"))
    assert [(row["tag"],row["salt"]) for row in series]==[("default",""),("allgreen86-A","allgreen86-A"),("allgreen86-B","allgreen86-B")]
    prev=""
    official=read(log/"verify_default.json")
    for row in series:
        tag,salt=row["tag"],row["salt"]
        assert prev<=row["started_utc"]<row["finished_utc"] and int(row["exit_code"])==0
        prev=row["finished_utc"]
        output=log/f"verify_{tag}.json"
        timing=log/f"verify_{tag}.time.txt"
        t=timing.read_text()
        assert "taskset -c 0,1 " in t and (" --salt "+salt+'"') in t and "Exit status: 0" in t
        rss=int(re.search(r"Maximum resident set size \(kbytes\): (\d+)",t)[1])
        assert rss==int(row["rss_kib"])<=3145728
        d=read(output)
        assert d==official and d["status"]=="PASS" and d["verified_shots"]==94272
        assert d["submission_sha256"]==m["submission_sha256"]
        assert d["num_ops"]==a["total_gates"] and d["num_qubits"]==405 and d["toffoli_count"]==14431
        r=d["resources"]
        assert r["angles_within_cap"] and r["angles_qubits"]==a["max_qubits"]
        assert r["angles_toffoli_per_pass"]==a["total_ccx"] and r["heuristic_toffoli"]==6439
        met=d["metrics"]
        assert max(met["error_1"],met["error_2"])<=0.02 and met["Lambda"]>49
        assert met["E_gap"]>3.914898 and met["gap_in_domain"] and met["lambda_eff"]==d["lambda_eff"]
        assert d["score"]==met["lambda_eff"]*14431*405
        row.update(json_sha256=sha(output),time_sha256=sha(timing),score=d["score"],verified_shots=d["verified_shots"],
                   status=d["status"],initial_seed_hex=h((m["submission_sha256"]+salt).encode()) if salt else m["submission_sha256"])
    assert len(set(row["initial_seed_hex"] for row in series))==3
    assert len(set(row["json_sha256"] for row in series))==1
    score=Decimal(str(official["score"]))
    reference=Decimal(str(p["reference_score"]))
    threshold=Decimal("274279553.92")
    polish=read(log/"schedule_probe.json")
    assert polish["seconds"]<=180 and len(polish["trials"])==15
    assert all(t["ccx"]>=t["baseline"] for t in polish["trials"])
    peak_build=max(stage["peak_rss_bytes"]["tree_sampled"] for build in (b,c["build"]) for stage in build["native_stages"])
    summary=dict(status="PASS",official_passes=3,serial=True,verified_shots_total=sum(t["verified_shots"] for t in series),
       score=official["score"],score_to_cents=str(score.quantize(Decimal("0.01"))),reference_77=p["reference_score"],
       delta_vs_77_exact_decimal=str(score-reference),threshold=str(threshold),within_threshold_unrounded=score<=threshold,
       within_threshold_to_cents=score.quantize(Decimal("0.01"))<=threshold,difference_from_threshold=str(score-threshold),
       rounds=series,peak_wsl_rss_kib=max(int(t["rss_kib"]) for t in series),max_sampled_compile_tree_bytes=peak_build,
       peak_symbolic_worker_bytes=max(b["cpu"]["peak_rss_bytes"],c["build"]["cpu"]["peak_rss_bytes"],check["resources"]["peak_rss_bytes"],a["peak_rss_bytes"]),
       compiler_job_peak_commit_bytes=max(b["driver"]["job_peak_commit_bytes"],c["driver"]["job_peak_commit_bytes"]),
       sha256=dict(source=sha("source.zip"),best=a["zip_sha256"],verifier=p["sha256"]["Google"]["verify.py"],
                   submission=m["submission_sha256"],table=a["source_table_sha256"],post_sign=a["post_sign_sha256"]),
       verifier_and_release_unchanged=True,official_resources=official["resources"],official_metrics=official["metrics"],
       release_members_identical=c["byte_identical_members"],zip_byte_identical=True,matched_Astra84_members=16,
       symbolic_transitions=a["transitions_verified_exact"],scratch_leaks=a["scratch_leaks"],phase_residuals=a["phase_residuals"],
       raw_audit_mutations_rejected=a["mutations_rejected"],additional_tail_faults_rejected=a["extra_tail_faults_rejected"],
       reference_suite_mutations_rejected=check["mutations_rejected"],max_wire_bit_id=a["max_wire_bit_id"],total_z_pow=a["total_z_pow"],
       schedule_seconds=polish["seconds"],schedule_ties=sum(t["ccx"]==t["baseline"] for t in polish["trials"]))
    assert max(summary[k] for k in ("peak_symbolic_worker_bytes","max_sampled_compile_tree_bytes","compiler_job_peak_commit_bytes"))<=450000000
    # The preliminary envelope was superseded only to include the full
    # ASF license. All three salts were rerun after packaging. Keep runs
    # separate because both sets have the same three seeds.
    prelim=read(log/"preliminary/summary.json")
    change=read(log/"package_comparison.json")
    fixed="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert sha("src/LICENSE")==sha("release/LICENSE")==change["license_sha256"]==p["license"]["sha256"]==fixed
    assert prelim["official_passes"]==3 and prelim["rounds"][-1]["finished_utc"]<series[0]["started_utc"]
    assert prelim["sha256"]["submission"]==m["submission_sha256"]==change["identical_official_submission_sha256"]
    assert change["release/best.zip"]["unchanged"]==p["reference_bytes"]
    assert set(change["release/best.zip"]["changed"])=={"manifest.json","LICENSE"}
    assert set(change["source.zip"]["changed"])=={"README.md","LICENSE"}
    for kind,filename in (("source","source.zip"),("best","release/best.zip")):
        assert prelim["sha256"][kind]==change[filename]["first_sha256"]
        assert summary["sha256"][kind]==change[filename]["final_sha256"]
    for row in series:
        name="verify_"+row["tag"]+".json"
        assert sha(log/"preliminary"/name)==row["json_sha256"]
    assert (log/"preliminary"/"before.sha256").read_bytes()==(log/"preliminary"/"after.sha256").read_bytes()
    summary.update(preliminary_passes=3,repeated_same_salts=True,distinct_salts=3,all_runs_serial=True,
        license_sha256=fixed,all_official_payload_files_identical=True,
        windows_worker_threads=1,windows_cpu_affinity=b["cpu"]["affinity"],
        windows_observed_max_os_threads_including_runtime=max(t["resources"]["os_threads_including_loader"] for v in (b,c["build"]) for t in v["loaders"]))
    save("summary.json",summary)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    {"preflight":preflight,"summary":conclude}[sys.argv[1]]()
