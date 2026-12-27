# SPDX-License-Identifier: Apache-2.0
"""Isolated source build. Regenerate every numerical and Boolean input from formulas."""
from pathlib import Path
import os,sys,json,hashlib,time
root=Path(__file__).resolve().parent
os.chdir(root)
(root/'tmp').mkdir(exist_ok=True)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                  TMP=str(root/'tmp'),TEMPDIR=str(root/'tmp'),TEMP=str(root/'tmp'),TMPDIR=str(root/'tmp'))
import numpy as np,scipy
from build import build,sha
from oracle import config,calibrate
from ledger import compute

jobs=dict(output=7,direct6=60,dd7=71,dd6=6)
def main():
    report={}
    for folder in sys.argv[1:] or list(jobs):
        tag=jobs[folder]
        start=time.monotonic()
        config.cache_clear()
        p=root/f'tmp/calibrationB{tag}.json'
        calibrate(tag,p)
        build(folder,True,tag)
        compute(folder)
        digests={s:sha(root/folder/s) for s in ('invsqrt.kmx','invsqrt.kmb','parent.kmx')}
        report[folder]=dict(variant=tag,sha256=digests,elapsed_seconds=time.monotonic()-start)
        (root/'rebuild_receipt.json').write_text(json.dumps(dict(jobs=report,python=sys.version,numpy=np.__version__,scipy=scipy.__version__),indent=2)+'\n')
        print('REBUILT',folder,digests,flush=True)
if __name__=='__main__':main()
