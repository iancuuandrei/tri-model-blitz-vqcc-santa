# Execute the same cold pipeline in sections while developing the CPU-only finish.
from pathlib import Path
import hashlib
def section(p):
    data=Path(p).read_bytes()
    print("SOURCE",p,hashlib.sha256(data).hexdigest(),flush=True)
    exec(compile(data,p,"exec"),globals())
for p in ["01_inputs.py","02_kernels.py","03_engine.py","04_lock.py"]:
    section(p)
def finish(*args,**kw):
    section("05_finish.py")
    return globals()["finish"](*args,**kw)
section("06_run.py")
