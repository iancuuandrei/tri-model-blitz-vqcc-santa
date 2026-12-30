#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Modified for Astra #161. See NOTICE.
# Modified for Astra 148. See NOTICE.
# Astra 134. Modified from Astra 100. Adapted from the Astra 89 / Astra 86 / Neon 77 serial verifier harness.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LC_ALL=C
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
# Create a transient, private user scope. The verifier command is unchanged.
if [[ "$1" != "--in-scope" ]]; then
    exec systemd-run --user --scope -q -p MemoryHigh=904M -p MemoryMax=912M -p MemorySwapMax=512M \
         bash "$(realpath -e "$0")" --in-scope "$@"
fi
shift
cg="/sys/fs/cgroup$(cut -d : -f3 /proc/self/cgroup)"
test "$(cat "$cg/memory.max")" = 956301312
test "$(cat "$cg/memory.high")" = 947912704
test "$(cat "$cg/memory.swap.max")" = 536870912
if [[ "$#" != 5 || "$1" != "--threads" || "$2" != "2" ]]; then
    echo "Usage: bash run_wsl_certify134.sh --threads 2 GOOGLE_ROOT RELEASE_DIR LOG_DIR" >&2
    exit 2
fi
root="$(realpath -e "$3")"
rel="$(realpath -e "$4")"
log="$(realpath -e "$5")"
src="$(dirname "$(realpath -e "$0")")"
python="$root/.venv/bin/python"
official="$root/data/official/verifiers/dfthcsos"
verify="$official/verify.py"
pin=0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d
test -x "$python"
test -x /usr/bin/time
test -r "$src/official.json"
test -f "$rel/best.zip"
for file in build.json independent_zip_audit.json clean_rebuild.json native_faults.json; do test -r "$log/$file"; done
for file in before.sha256 serial.tsv salt0.json salt1.json salt2.json summary.json; do
    if [[ -e "$log/$file" ]]; then echo "Use a fresh log directory" >&2; exit 2; fi
done
# Directory lock prevents simultaneous re-entry for this log directory.
mkdir "$log/.serial134"
temp="$log/.serial134"
trap 'rmdir "$temp"' EXIT
export TMPDIR="$temp" HOME="$temp" XDG_CACHE_HOME="$temp"
cd "$rel"
ulimit -v 3145728
ulimit -c 0
# verify.py accepts --salt and has no --threads flag. Constrain the process here.
taskset -cp 0,1 "$$" > "$log/affinity.txt"
{
    grep "^Cpus_allowed_list" /proc/self/status
    printf "wrapper_threads=%s\nvirtual_memory_kib=%s\nrss_limit_kib=983040\n" "$2" "$(ulimit -v)"
    env | grep -E '^(CUDA_VISIBLE_DEVICES|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMEXPR_NUM_THREADS|PYTHONDONTWRITEBYTECODE|RAYON_NUM_THREADS|BLIS_NUM_THREADS|VECLIB_MAXIMUM_THREADS)=' | sort
    "$python" -B -V
    uname -srmo
    echo "$cg"
    for name in memory.max memory.high memory.swap.max; do echo "$name=$(cat "$cg/$name")"; done
    "$python" -B -c 'import kickmix, numpy,hashlib; print("numpy",numpy.__version__);print("kickmix",kickmix.__file__,hashlib.sha256(open(kickmix.__file__,"rb").read()).hexdigest())'
} >> "$log/affinity.txt"
check_pin() {
    [[ "$(sha256sum "$verify" | cut -d ' ' -f1)" == "$pin" ]]
}
snapshot() {
    sha256sum "$verify" "$official"/__init__.py "$official"/scoreinfra/*.py \
      "$official"/FeMoCo76o113e.{fcidump,fixed_shifts.npz} \
      best.zip submission.npz tree_edges.npy angle_k_{0..14}.kmb LICENSE NOTICE
}
after() {
    snapshot > "$log/after.sha256"
    head -1 "$log/after.sha256" > "$log/verifier_after.sha256"
}
snapshot > "$log/before.sha256"
head -1 "$log/before.sha256" > "$log/verifier_before.sha256"
trap 'after; rmdir "$temp"' EXIT
check_pin
"$python" -B - "$log" "$src/official.json" "$official" <<'PY'
from pathlib import Path
import zipfile,hashlib,json,sys,resource,os
assert os.sched_getaffinity(0)=={0,1} and os.environ["CUDA_VISIBLE_DEVICES"]==""
assert resource.getrlimit(resource.RLIMIT_AS)[0]==3145728*1024
log,conf,ref=map(Path,sys.argv[1:])
pins=json.loads(conf.read_text())
snapshot=[s.split("  ",1) for s in (log/"before.sha256").read_text().splitlines()]
assert len(snapshot)==29
assert {Path(path).relative_to(ref).as_posix():digest for digest,path in snapshot if Path(path).is_absolute()}==pins
with zipfile.ZipFile("best.zip") as z:
    expected={f"angle_k_{k}.kmb" for k in range(15)}|{"LICENSE","NOTICE","submission.npz","tree_edges.npy"}
    assert len(z.namelist())==len(expected) and set(z.namelist())==expected
    assert z.testzip() is None and all(z.read(n)==Path(n).read_bytes() for n in expected)
    assert set(p.name for p in Path(".").iterdir())==expected|{"best.zip"}
    b,a,c=(json.loads((log/n).read_text()) for n in ("build.json","independent_zip_audit.json","clean_rebuild.json"))
    m=b["manifest"]
    assert c["status"]==a["status"]==b["status"]=="PASS" and c["byte_identical_members"]==19
    assert c["byte_identical_required_artifacts"]==18 and c["temporary_directory_removed"]
    assert a["zip_sha256"]==c["rebuilt_zip_sha256"]==b["best_zip_sha256"]==hashlib.sha256(Path("best.zip").read_bytes()).hexdigest()
    assert a["submission_sha256"]==m["submission_sha256"]
    assert m["sha256"]==a["member_sha256"]=={n:hashlib.sha256(z.read(n)).hexdigest() for n in expected}
    assert a["transitions_verified_exact"]==44190 and a["mutations_rejected"]==315 and a["extra_tail_faults_rejected"]==30
    assert a["phase_residuals"]==a["total_z_pow"]==a["scratch_leaks"]==a["word_errors"]==a["selection_errors"]==0
    native=json.loads((log/"native_faults.json").read_text())
    assert native["status"]=="PASS" and native["native_faults_rejected"]==len(native["faults"])==30
    assert native["submission_sha256"]==a["submission_sha256"] and native["clean_word_errors"]==0
    assert native["loader_sha256"]=={n:m["sha256"][n] for n in expected if n.endswith(".kmb")}
    assert a["total_ccx"]==m["ccx_per_pass"]==3587 and a["max_qubits"]<=128
    assert m["angle_word_sha256"]==a["post_sign_sha256"]=="1a7a55b038a8e1379b74b44de64dc1606d19a9a7df4c6580adea602f0c8089bc"
    assert m["max_U_difference"]==0 and a["unchanged_npy_payloads"]==8
PY
printf 'tag\tsalt\tstarted_utc\tfinished_utc\texit_code\trss_kib\tmem_available_before_kib\n' > "$log/serial.tsv"
for i in 0 1 2; do
    case "$i" in 0) salt="";; 1) salt="v10_161_salt1";; 2) salt="v10_161_salt2";; esac
    tag="salt$i"
    sha256sum "$verify" > "$log/$tag.before.sha256"
    check_pin
    avail="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
    test "$avail" -ge 983040
    start="$(date -u +%FT%T.%NZ)"
    echo "$start Starting $tag"
    status=0
    /usr/bin/time -v -o "$log/$tag.time.txt" taskset -c 0,1 "$python" -B -u "$verify" "$rel" --salt "$salt" \
        > "$log/$tag.json" 2> "$log/$tag.stderr.txt" || status=$?
    end="$(date -u +%FT%T.%NZ)"
    rss="$(awk '/Maximum resident set size/ {print $NF}' "$log/$tag.time.txt")"
    printf "%s\t%s\t%s\t%s\t%d\t%s\t%s\n" "$tag" "$salt" "$start" "$end" "$status" "$rss" "$avail" >> "$log/serial.tsv"
    sha256sum "$verify" > "$log/$tag.after.sha256"
    check_pin
    cmp "$log/$tag.before.sha256" "$log/verifier_before.sha256"
    cmp "$log/$tag.after.sha256" "$log/verifier_before.sha256"
    if [[ "$status" != 0 ]]; then
        cat "$log/$tag.json" "$log/$tag.stderr.txt" "$log/$tag.time.txt" >&2
        exit "$status"
    fi
    {
        for name in memory.peak memory.swap.peak memory.events; do
            if [[ -r "$cg/$name" ]]; then echo "$name"; cat "$cg/$name"; fi
        done
    } > "$log/$tag.cgroup.txt"
    test "$rss" -gt 0 && test "$rss" -le 983040 || exit 3
    "$python" -B - "$log/$tag.json" "$tag" "$rss" "$log/build.json" <<'PY'
import json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
m=json.loads(Path(sys.argv[4]).read_text())["manifest"]
a,r=d["metrics"],d["resources"]
assert d["status"]=="PASS" and "error" not in d and d["submission_sha256"]==m["submission_sha256"]
assert d["verified_shots"]==1473*64 and d["num_ops"]==m["ops_per_pass"]
assert d["brot"]==7 and d["batch_size"]==5 and d["num_circuits"]==15
assert r["angles_toffoli_per_pass"]==m["ccx_per_pass"]==3587
assert r["angles_qubits"]==m["max_qubits"]<=128 and r["angles_within_cap"] is True
assert r["heuristic_toffoli"]==6245 and d["num_qubits"]==405
assert d["toffoli_count"]==6245+2*m["ccx_per_pass"]
assert max(a["error_1"],a["error_2"])<=0.020 and a["Lambda"]>49
assert a["E_gap"]>3.914898 and a["gap_in_domain"] is True
assert d["score"]==a["lambda_eff"]*d["toffoli_count"]*405
assert abs(d["score"]-255867012.90521103) < 0.01
print(sys.argv[2],d["status"],"score",d["score"],"shots",d["verified_shots"],"peak KiB",sys.argv[3])
PY
done
after
cmp "$log/before.sha256" "$log/after.sha256"
cmp "$log/verifier_before.sha256" "$log/verifier_after.sha256"
cmp "$log/salt0.json" "$log/salt1.json"
cmp "$log/salt0.json" "$log/salt2.json"
trap 'rmdir "$temp"' EXIT
"$python" -B - "$log" <<'PY'
from pathlib import Path
from decimal import Decimal
import csv,hashlib,json,sys
log=Path(sys.argv[1])
def read(name):return json.loads((log/name).read_text())
def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
runs=list(csv.DictReader((log/"serial.tsv").read_text().splitlines(),delimiter="\t"))
assert [r["salt"] for r in runs]==["","v10_161_salt1","v10_161_salt2"]
z=read("salt0.json")
m=read("build.json")["manifest"]
a=read("independent_zip_audit.json")
c=read("clean_rebuild.json")
last=""
for i,r in enumerate(runs):
    assert last<r["started_utc"]<r["finished_utc"]
    last=r["finished_utc"]
    tag=f"salt{i}"
    assert r["tag"]==tag and read(tag+".json")==z
    for key in ("rss_kib","mem_available_before_kib","exit_code"):r[key]=int(r[key])
    assert 0<r["rss_kib"]<=983040 and r["exit_code"]==0
    seed=z["submission_sha256"]
    if r["salt"]:seed=hashlib.sha256((seed+r["salt"]).encode()).hexdigest()
    vb=(log/(tag+".before.sha256")).read_text().split()[0]
    va=(log/(tag+".after.sha256")).read_text().split()[0]
    assert vb==va==(log/"verifier_before.sha256").read_text().split()[0]
    r.update(reported_errors=0,ccx_per_pass=z["resources"]["angles_toffoli_per_pass"],
             qubits=z["num_qubits"],rss_mib=r["rss_kib"]/1024,shots_per_address=64,
             stderr_sha256=h(log/(tag+".stderr.txt")),stderr_bytes=(log/(tag+".stderr.txt")).stat().st_size,
             verifier_sha256_before=vb,verifier_sha256_after=va,seed_hex=seed,score=z["score"],status=z["status"],verified_shots=z["verified_shots"],
             json_sha256=h(log/(tag+".json")),time_log_sha256=h(log/(tag+".time.txt")))
assert len(set(r["seed_hex"] for r in runs))==3
n=m["ccx_per_pass"]
previous=Decimal("255449772.34824422")
current=Decimal(str(z["score"]))
summary=dict(status="PASS",scope="local official Google verifier under WSL",runs=runs,salts_passed=3,
    verified_shots=sum(r["verified_shots"] for r in runs),reported_errors=0,score=z["score"],ccx_per_pass=n,
    per_loader=[r["ccx"] for r in read("build.json")["loaders"]],qubits=z["num_qubits"],walk_toffoli=z["toffoli_count"],
    metrics=z["metrics"],resources=z["resources"],submission_sha256=z["submission_sha256"],
    source_zip_sha256=c["source_zip_sha256"],best_zip_sha256=h(Path("best.zip")),
    max_U_difference=m["max_U_difference"],angle_word_sha256=m["angle_word_sha256"],input_sha256=m["source_table_sha256"],
    peak_rss_kib=max(r["rss_kib"] for r in runs),rss_limit_kib=983040,rlimit_as_kib=3145728,serial=True,
    verifier_sha256_before=(log/"verifier_before.sha256").read_text().split()[0],
    verifier_sha256_after=(log/"verifier_after.sha256").read_text().split()[0],
    before_sha256=h(log/"before.sha256"),after_sha256=h(log/"after.sha256"),unchanged_snapshot_entries=29,
    baseline148=dict(score=str(previous),ccx_per_pass=3596),score_savings_vs_148=str(previous-current),
    ccx_savings_vs_148=3596-n,ccx_salt_std=0.0,score_salt_std=0.0,conditional_ccz=0,
    input="lower.npz",beats_148=current<previous,score_display=f"{current:,.2f}",
    certification="CERTIFIED",scope_memory_max_mib=912,scope_memory_high_mib=904,
    native_faults_rejected=read("native_faults.json")["native_faults_rejected"],
    per_loader_sha256={k:v for k,v in m["sha256"].items() if k.endswith(".kmb")},
    official_sha256={Path(p).name:d for d,p in (s.split("  ",1) for s in (log/"before.sha256").read_text().splitlines()) if Path(p).name in ("verify.py","circuits.py","costs_prepare.py","dfthc_math.py")},
    npy_sha256=a["npy_payload_sha256"],
    npy_entries_identical=a["unchanged_npy_payloads"],forward=a["forward"],reverse=a["reverse"],
    selection_errors=a["selection_errors"],word_errors=a["word_errors"],scratch_leaks=a["scratch_leaks"],
    peak_rss_mib=max(r["rss_kib"] for r in runs)/1024,device="CPU",affinity=[0,1],transitions=a["transitions_verified_exact"],
    mutations_rejected=a["mutations_rejected"],extra_tail_faults_rejected=a["extra_tail_faults_rejected"],
    max_angle_qubits=a["max_qubits"],hmr_residual=a["phase_residuals"],z_pow=a["total_z_pow"],
    byte_identical_required_artifacts=c["byte_identical_required_artifacts"],byte_identical_members=c["byte_identical_members"],
    zip_byte_identical=c["zip_byte_identical"],temporary_directory_removed=c["temporary_directory_removed"])
assert summary["verified_shots"]==282816 and summary["before_sha256"]==summary["after_sha256"]
(log/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
PY
echo "3/3 PASS. Verifier, reference data and release hashes unchanged."
