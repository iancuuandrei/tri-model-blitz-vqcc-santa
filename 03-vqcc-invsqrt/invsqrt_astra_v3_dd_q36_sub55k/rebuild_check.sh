#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
base="$PWD"
d="$base/$1"
mkdir "$d"
"$p" -B -m zipfile -e source.zip "$d"
cd "$d"
sha256sum --quiet -c SOURCES.sha256
"$p" -B -u rebuild.py
cmp "$base/invsqrt.kmb" invsqrt.kmb
cmp "$base/pc36.kmx" invsqrt.kmx
cmp "$base/d3.kmx" generated.kmx
"$p" -B -c "import json,hashlib,pathlib; p=pathlib.Path; h=lambda x: hashlib.sha256(p(x).read_bytes()).hexdigest(); r=json.loads(p('rebuild_receipt.json').read_text()); r.update(source_sha256=h('../source.zip'),cmp_kmb=True,cmp_pre_cleanup_kmx=True,cmp_post_cleanup_kmx=True,source_manifest_valid=True); p('../rebuild_receipt.json').write_text(json.dumps(r,indent=2)+'\n')"
cat "$base/rebuild_receipt.json"
