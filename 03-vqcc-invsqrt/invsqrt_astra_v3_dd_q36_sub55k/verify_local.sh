#!/usr/bin/env bash
# Run with systemd-run --user --scope -p MemoryMax=2900M -p MemorySwapMax=0 bash verify_local.sh ...
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
export TMPDIR="$PWD" QHDL_WORK="$PWD/qhdl_work"
export QHDL_OUTPUTS="$PWD/qhdl_outputs"
base=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$base/.venv/bin/python"
export QHDL_OFFICIAL_ROOT="$base/data/official" QHDL_KICKMIX_PYTHON="$py"
official="$base/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
arena=/mnt/d/tri-model-blitz/00-alphaevolve-arena
vqk="$arena/sota_infra/bin/vqk"
scripts="$arena/research/sota_repos/manwithacat-tools/scripts"
mkdir -p evidence
case "$1" in
  compile)
    "$py" -B -c "from kickmix import Circuit;import sys;Circuit.from_file(sys.argv[1]).to_file(sys.argv[2],format='kmb')" "$2.kmx" "$2.kmb"
    sha256sum "$2.kmb"
    ;;
  fast)
    "$vqk" verify invsqrt "$2" --threads 2 --shots-per-x 1 | tee "evidence/$2.vqk.json"
    ;;
  branch)
    "$py" -B prove_branches.py "$2" | tee "evidence/$2.proof.log"
    ;;
  qhdl)
    mkdir -p "$QHDL_WORK" "$QHDL_OUTPUTS"
    "$py" -I -B "$scripts/qhdl.py" open -c "$PWD/$2" > evidence/qhdl-open.json
    "$py" -I -B "$scripts/qhdl.py" peak -c "$PWD/$2" > evidence/qhdl-peak.json
    "$py" -B check_outcome_parts.py "$scripts" "$3" "$2" > evidence/activation.log
    ;;
  official)
    sha256sum "$official" "$2" | tee evidence/verifier_inputs.txt
    "$py" -B -c "import secrets; print(*[secrets.token_hex(24) for i in range(3)],sep='\n')" > evidence/salts.txt
    i=0
    while read -r salt; do
      i=$((i+1))
      echo "official $i start $(date --iso-8601=seconds)" | tee -a evidence/timing.txt
      /usr/bin/time -v -o "evidence/official-$i.resources" "$py" -B "$official" "$2" --max-workers 2 --salt "$salt" > "evidence/official-$i.json"
      cat "evidence/official-$i.json"
      echo "official $i end $(date --iso-8601=seconds)" | tee -a evidence/timing.txt
    done < evidence/salts.txt
    ;;
esac
