# SPDX-License-Identifier: Apache-2.0
"""Optional native preflight, without the Linux verifier. Stop just before importing kickmix."""
from pathlib import Path
import os,json,sys,runpy,subprocess
root=Path(__file__).resolve().parent
os.chdir(root)
if not hasattr(os,'sched_getaffinity'):
    import ctypes
    def affinity(pid):
        assert pid==0
        w=ctypes.windll.kernel32
        process=ctypes.c_size_t()
        system=ctypes.c_size_t()
        assert w.GetProcessAffinityMask(w.GetCurrentProcess(),ctypes.byref(process),ctypes.byref(system))
        return {i for i in range(64) if process.value>>i&1}
    os.sched_getaffinity=affinity
def stage(args):
    assert Path(args[3]).name=='component.py' and args[-1]=='fullnp'
    (root/'tmp/emit_args.json').write_text(json.dumps(args[3:]))
    print('Staged clean source up to the component entry')
    return 0
subprocess.call=stage
runpy.run_path(str(root/'stack/run.py'),run_name='__main__')

