# SPDX-License-Identifier: Apache-2.0
"""PATCH_HOOK: centre 2x2 outer products (hook_center_outer.py) + end-node dual-number jet:
endnode forward 'Ui ^= p1*d1; t1 = p0*d1 + p1*d0' (three 42-T products) -> one 99-T jet (s,a,u,w) = (p1,p0,d1,d0).
usage: hook_combo.py MEMBER_DIR"""
import subprocess, sys
from pathlib import Path
member = Path(sys.argv[1])
tools = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(tools / 'hook_center_outer.py'), str(member)], check=True)
old = ("        xor_product(b, p1, d1, Ui)\n"
       "        t1 = b.alloc_qubits(12); xor_product(b, p0, d1, t1); xor_product(b, p1, d0, t1)\n")
new = ("        # opus55 conversion_v2: Ui ^= p1*d1 and t1 = p1*d0 + p0*d1 as one 99-T dual-number jet (was 3 x 42 T)\n"
       f"        import sys as _s; _s.path.insert(0, {str(tools)!r}); import dualjet as _dj\n"
       "        t1 = b.alloc_qubits(12); _dj.emit(b, p1, p0, d1, d0, Ui, t1)\n")
# run_narrow.py (direct-bezout run) copies the takeover run's endnode.py over code/endnode.py at build time:
# patch that source copy (and code/endnode.py, which it replaces).
for p in (member / 'fixed_input/runs/20261117T055000Z-dqi-takeover/endnode.py', member / 'code' / 'endnode.py'):
    s = p.read_text()
    assert s.count(old) == 1, p
    p.write_text(s.replace(old, new))
    print('end-node jet fused in', p)
