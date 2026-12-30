"""Rebuild the V3 DD entry from the reversible programs and selected fit."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
from kickmix import Circuit
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
# Match the dependency-free dynamic program used in the original Windows run.
sys.modules['numba']=None
from build_v3 import build
from compact_pass import optimize
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
    start=time.monotonic()
    cfg=json.loads(Path('refit_32.json').read_text())
    c,X=build(cfg,'nets36','generated')
    optimize('generated.kmx','invsqrt.kmx')
    Circuit.from_file('invsqrt.kmx').to_file('invsqrt.kmb',format='kmb')
    expected=Path('expected.sha256').read_text().split()[0]
    got=sha('invsqrt.kmb')
    receipt=dict(expected_sha256=expected,rebuilt_sha256=got,byte_identical=(got==expected),
        bytes=Path('invsqrt.kmb').stat().st_size,pre_cleanup_kmx_sha256=sha('generated.kmx'),
        kmx_sha256=sha('invsqrt.kmx'),python=sys.version.split()[0],numpy=np.__version__,
        seconds=round(time.monotonic()-start,3))
    Path('rebuild_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    if got!=expected:raise SystemExit('Rebuild mismatch')
if __name__=='__main__':main()
