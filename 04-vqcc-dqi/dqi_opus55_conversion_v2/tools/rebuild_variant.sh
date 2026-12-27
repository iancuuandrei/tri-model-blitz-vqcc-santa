#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Rebuild the conversion_v2 DQI variant from the grand-fusion Apache-2.0 source archive (WSL, ext4 scratch).
#   1. fresh extraction of dqi_astra_q889_grand_fusion/source.zip into $ROOT (data/ and .venv symlinked)
#   2. generator member 'fo23' with PATCH_HOOK=hook_combo.py (centre 2x2 outer products + end-node dual jet)
#   3. the grand fusion's own post-passes: compile_macros.py, lower.py fo23, specialize (final, Q=889)
# Expected: fo23/full.kmb 2556f289..., fo23/width_final/q889.kmb 87a02f18... (333,173 static T, Q=889).
# Control: the same steps with member 'fusion' and no hook reproduce 7c7d9376... and 5b53c3b0... (grand fusion).
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
ROOT=${ROOT:-$HOME/opus55_conv_v2/gf_root}
MEMBER=${MEMBER:-fo23}
if [[ ! -d $ROOT ]]; then
  mkdir -p $ROOT/04-google-quantum-vqcc
  ln -s $PROJ/data $ROOT/04-google-quantum-vqcc/data
  ln -s $PROJ/.venv $ROOT/04-google-quantum-vqcc/.venv
  (cd $ROOT && $PROJ/.venv/bin/python -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); [None for n in z.namelist() if n.startswith('/') or '..' in n.split('/')] ; z.extractall('.')" \
     $PROJ/sota_strike/dqi_astra_q889_grand_fusion/source.zip)
  G=$ROOT/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion
  mkdir -p $G/engine
  cp $PROJ/sota_strike/dqi_astra_q889_grand_fusion/engine/SHA256SUMS.txt \
     $PROJ/sota_strike/dqi_astra_q889_grand_fusion/engine/kickmix_engine-0.6.0-cp312-abi3-manylinux_2_28_x86_64.whl $G/engine/
fi
G=$ROOT/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion
PATCH_HOOK=${PATCH_HOOK-$TOOLS/hook_combo.py} "$TOOLS/gen_build.sh" "$MEMBER"
cd $G
source env.sh
ulimit -v 11010048
python -B compile_macros.py > /dev/null
python -uB lower.py "$MEMBER"
python -B -c "import specialize as s; s.F=s.ROOT/'$MEMBER'; s.main('final',[889])"
sha256sum "$MEMBER/full.kmb" "$MEMBER/width_final/q889.kmb"
