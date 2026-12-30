# SPDX-License-Identifier: Apache-2.0
"""Negative control. Invoke unmodified Google Windows verifier on the rejected chemistry table."""
import guard157 as guard
guard.pin()
import sys,ctypes as ct,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[2]/'00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km'))
import kickmix as km
import importlib
model=importlib.import_module('dfthcsos.verify')
assert hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()==json.loads(Path('official.json').read_text())['verify.py']
assert hashlib.sha256(Path(km.__file__).read_bytes()).hexdigest()=='cf84657d91fb53d7558872ac64969dd5ad88d0bf7fdd8ae5f7e00b8c95fdf4cc'
try:
    v=model.verify(Path('compiled/diagnostic_P7'),format='kmb',shots_per_address=64,salt='')
except AssertionError as exc:
    v=dict(status='REJECTED',reason=str(exc))
buf=(ct.c_size_t*11)()
assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),buf,ct.sizeof(buf))
v.update(peak_rss=int(buf[1]),checker='dfthcsos.verify.verify',shots=64)
print(v)
Path('receipts/diagnostic_P7.windows.json').write_text(json.dumps(v,indent=2))

