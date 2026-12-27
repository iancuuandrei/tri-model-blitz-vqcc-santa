# SPDX-License-Identifier: Apache-2.0
"""PATCH_HOOK for gen_build.sh: install the spy call tracer (spy.py) in a prepared member's code/component.py.
Only INFO_TAG instructions are added to the emitted circuit.
usage: instrument_hook.py MEMBER_DIR"""
import sys
from pathlib import Path
member = Path(sys.argv[1])
tools = Path(__file__).resolve().parent
comp = member / 'code' / 'component.py'
s = comp.read_text()
a = "    trace.install(V7, CE, inst, b, a.out)\n"
assert s.count(a) == 1
s = s.replace(a, a + f"    sys.path.insert(0, {str(tools)!r}); import spy; spy.install(b, a.out)\n")
z = "b.complete()\nfusion_core.report(a.out)"
assert s.count(z) == 1
s = s.replace(z, "if 'spy' in sys.modules: sys.modules['spy'].finish()\n" + z)
comp.write_text(s)
print('spy installed in', comp)
