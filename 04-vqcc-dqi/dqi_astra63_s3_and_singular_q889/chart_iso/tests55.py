# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Isolate each regression in a child with NumPy and Kickmix already loaded."""
import os,runpy,sys,traceback
from pathlib import Path
ROOT=Path(__file__).absolute().parent
import numpy
import kickmix
tests="""test_narrow19.py test_fused19.py test_inverse20.py test_reduced17.py
test_fused.py test_phase77.py test_retire.py test_lift64.py test_pair67.py
test_stream.py test17.py test_hoist5.py test_phase55.py test_dynamic55.py
test_scan55.py""".split()
for t in tests:
    print('Regression',t,flush=True)
    pid=os.fork()
    if pid==0:
        try:
            os.chdir(ROOT)
            sys.argv=[t]
            if t=='test_dynamic55.py':sys.argv.append('receipts/dynamic-rank.json')
            runpy.run_path(str(ROOT/t),run_name='__main__')
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)
    _,status=os.waitpid(pid,0)
    if status:raise RuntimeError((t,status))
