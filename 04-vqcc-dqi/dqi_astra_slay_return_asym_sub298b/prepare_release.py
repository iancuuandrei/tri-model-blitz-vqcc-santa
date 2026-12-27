# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil,sys,hashlib
root=Path(__file__).parent
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
for sub in ['notices','stack/code','stack/fixed_input']:
 shutil.copytree(root/sub,out/sub,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.so','*.kmb','*.kmx'))
top="""LICENSE NOTICE account.py apply_jet.py charts.py charge_trace.py converter.py coupled.py emit.sh
extract_factor_order.py gap_kernels.py gf64_layout.json instrumentation.py inverse19.py jet_macros.py local_lower.py
mode_scan.py neon_kernels.py phase6.py phase_lift.py polarized_gf16_kernels.py post.py provision.py return_pass.py
sat_prove_polarized_gf16_r5.py scalar_events.py scope.sh source_cache.py specialize.py stack_core.py symmetry.py
test_arithmetic.py test_stream.py tower_terms.json validate.py THEOREM_POLARIZED_GF16_R5.md trace_search.cpp
vendor/dqi_source.zip""".split()
scripts="qhdl_kmb qhdl_edit qhdl_envelope qhdl_retain qhdl_measure_out qhdl_measure_first qhdl_lifetime_allocator register_allocator cirq_gf2_tower".split()
for p in top+['vendor/scripts/'+s+'.py' for s in scripts]:
 (out/p).parent.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(root/p,out/p)
print(out.resolve())
