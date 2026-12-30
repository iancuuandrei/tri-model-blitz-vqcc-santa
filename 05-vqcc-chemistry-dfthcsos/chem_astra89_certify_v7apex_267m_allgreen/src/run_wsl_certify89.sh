#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Astra 89. Adapted from Astra 86. Serial, hash-pinned adaptation of the Neon 77 verifier harness.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="-1" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LC_ALL=C
if [[ "$#" != 5 || "$1" != "--threads" || "$2" != "2" ]]; then
    echo "Usage: bash run_wsl_certify89.sh --threads 2 GOOGLE_ROOT RELEASE_DIR LOG_DIR" >&2
    exit 2
fi
root="$(realpath -e "$3")"
rel="$(realpath -e "$4")"
mkdir -p "$5"
log="$(realpath -e "$5")"
python="$root/.venv/bin/python"
official="$root/data/official/verifiers/dfthcsos"
verify="$official/verify.py"
pin=0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d
test -x "$python"
test -r "$log/build.json"
test -r "$log/independent_zip_audit.json"
test -r "$log/clean_rebuild.json"
test -x /usr/bin/time
test -f "$rel/best.zip"
if [[ -e "$log/before.sha256" || -e "$log/verify_default.json" ]]; then
    echo "Choose a fresh certification log directory" >&2
    exit 2
fi
temp="$(mktemp -d "$log/.tmp89.XXXXXXXX")"
trap 'rmdir "$temp"' EXIT
export TMPDIR="$temp" HOME="$temp" XDG_CACHE_HOME="$temp"
cd "$rel"
ulimit -v 3145728
ulimit -c 0
# The pinned CLI takes --salt but does not implement --threads. Accept the
# thread budget here and constrain every verifier launch to CPUs 0 and 1.
taskset -cp 0,1 "$$" > "$log/affinity.txt"
{
    grep "^Cpus_allowed_list" /proc/self/status
    printf "wrapper_threads=%s\nvirtual_memory_kib=%s\n" "$2" "$(ulimit -v)"
    env | grep -E '^(CUDA_VISIBLE_DEVICES|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMEXPR_NUM_THREADS|PYTHONDONTWRITEBYTECODE|RAYON_NUM_THREADS)=' | sort
    "$python" -B -V
} >> "$log/affinity.txt"
check_pin() {
    [[ "$(sha256sum "$verify" | cut -d ' ' -f1)" == "$pin" ]]
}
snapshot() {
    check_pin
    sha256sum "$verify" "$official"/__init__.py "$official"/scoreinfra/*.py \
        "$official"/FeMoCo76o113e.{fcidump,fixed_shifts.npz} \
        best.zip submission.npz angle_k_{0..14}.kmb LICENSE NOTICE
}
snapshot > "$log/before.sha256"
trap 'snapshot > "$log/after.sha256"; rmdir "$temp"' EXIT
head -1 "$log/before.sha256" > "$log/verifier_before.sha256"
"$python" -B - "$log/build.json" "$log/independent_zip_audit.json" "$log/clean_rebuild.json" <<'PY'
from pathlib import Path
import zipfile,hashlib,json,os,sys
assert os.sched_getaffinity(0)=={0,1} and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
with zipfile.ZipFile("best.zip") as z:
    expected={f"angle_k_{k}.kmb" for k in range(15)}|{"LICENSE","NOTICE","submission.npz"}
    assert len(z.namelist())==len(expected) and set(z.namelist())==expected
    assert z.testzip() is None and all(z.read(n)==Path(n).read_bytes() for n in expected)
    assert set(p.name for p in Path(".").glob("angle_k_*"))=={f"angle_k_{k}.kmb" for k in range(15)}
    b,a,c=(json.loads(Path(p).read_text()) for p in sys.argv[1:])
    m=b["manifest"]
    assert c["status"]==a["status"]=="PASS" and c["byte_identical_members"]==18
    assert a["zip_sha256"]==c["rebuilt_zip_sha256"]==b["best_zip_sha256"]==hashlib.sha256(Path("best.zip").read_bytes()).hexdigest()
    assert a["submission_sha256"]==m["submission_sha256"]
    assert m["sha256"]==a["member_sha256"]=={n:hashlib.sha256(z.read(n)).hexdigest() for n in expected}
PY
printf 'tag\tsalt\tstarted_utc\tfinished_utc\texit_code\trss_kib\n' > "$log/serial.tsv"
for tag in default allgreen89-A allgreen89-B; do
    salt="$tag"
    if [[ "$tag" == default ]]; then salt=""; fi
    check_pin
    start="$(date -u +%FT%T.%NZ)"
    echo "$start Starting $tag"
    status=0
    /usr/bin/time -v taskset -c 0,1 "$python" -B -u "$verify" "$rel" --salt "$salt" \
        > "$log/verify_$tag.json" 2> "$log/verify_$tag.time.txt" || status=$?
    end="$(date -u +%FT%T.%NZ)"
    rss="$(awk '/Maximum resident set size/ {print $NF}' "$log/verify_$tag.time.txt")"
    printf "%s\t%s\t%s\t%s\t%d\t%s\n" "$tag" "$salt" "$start" "$end" "$status" "$rss" >> "$log/serial.tsv"
    check_pin
    if [[ "$status" != 0 ]]; then
        cat "$log/verify_$tag.json" "$log/verify_$tag.time.txt" >&2
        exit "$status"
    fi
    test "$rss" -le 3145728
    "$python" -B - "$log/verify_$tag.json" "$tag" "$rss" "$log/build.json" <<'PY'
import json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
m=json.loads(Path(sys.argv[4]).read_text())["manifest"]
a,r=d["metrics"],d["resources"]
assert d["status"]=="PASS" and d["submission_sha256"]==m["submission_sha256"]
assert d["verified_shots"]==1473*64 and d["num_ops"]==m["ops_per_pass"]
assert d["brot"]==7 and d["batch_size"]==5 and d["num_circuits"]==15
assert r["angles_toffoli_per_pass"]==m["ccx_per_pass"]<=3870
assert r["angles_qubits"]<=128 and r["angles_within_cap"] is True
assert r["heuristic_toffoli"]==6439 and d["num_qubits"]==405
assert d["toffoli_count"]==6439+2*m["ccx_per_pass"]
assert max(a["error_1"],a["error_2"])<=0.01995 and a["Lambda"]>49
assert a["E_gap"]>3.914898 and a["gap_in_domain"] is True
assert d["score"]==a["lambda_eff"]*d["toffoli_count"]*405
print(sys.argv[2],d["status"],"score",d["score"],"shots",d["verified_shots"],"peak KiB",sys.argv[3])
PY
done
snapshot > "$log/after.sha256"
head -1 "$log/after.sha256" > "$log/verifier_after.sha256"
cmp "$log/before.sha256" "$log/after.sha256"
cmp "$log/verifier_before.sha256" "$log/verifier_after.sha256"
cmp "$log/verify_default.json" "$log/verify_allgreen89-A.json"
cmp "$log/verify_default.json" "$log/verify_allgreen89-B.json"
trap 'rmdir "$temp"' EXIT
echo "3/3 PASS. Verifier, reference data and release hashes unchanged."
