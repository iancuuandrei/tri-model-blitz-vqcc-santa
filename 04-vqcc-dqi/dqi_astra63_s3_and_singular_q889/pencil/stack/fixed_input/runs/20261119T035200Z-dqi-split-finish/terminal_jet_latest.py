# SPDX-License-Identifier: Apache-2.0
"""Rebuild terminal17 with only the original eight coupled products fused."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
base=here.parent/'20261119T020000Z-dqi-peak'/'build_fused_rank62.py'
out=Path(sys.argv[sys.argv.index('--out')+1])
component=out/'code'/'component.py'
source=component.read_text();mark='inst = CE.install(V7)'
assert source.count(mark)==1
# The joined precision and mask scope is installed later by held_stage_hook.
setup=f"sys.path.insert(0,{str(here)!r})\nimport terminal_jet_native\nterminal_jet_native.patch_incumbent()\n"
component.write_text(source.replace(mark,setup+mark))
exec(compile(base.read_text(),str(base),'exec'),dict(__file__=str(base),__name__='__main__'))
