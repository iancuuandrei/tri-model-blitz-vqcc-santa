# SPDX-License-Identifier: Apache-2.0
"""Isolated build and digest check. Run from a fresh extraction using python -I -B rebuild.py."""
from pathlib import Path
import sys, hashlib, subprocess, os, json
root=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(name):
    result={}
    for line in (root/name).read_text().splitlines():
        digest,relative=line.split('  ',1)
        p=(root/relative).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError(relative)
        result[relative]=digest
    return result
def main():
    check('MANIFEST.sha256')
    if '--check' not in sys.argv:
        folder=root/'output'
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError('Use a fresh extraction, or use --check to verify an existing build.')
        scratch=root/'tmp'
        scratch.mkdir(exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1',TMPDIR=str(scratch),TEMP=str(scratch),TMP=str(scratch))
        # Isolated mode ignores unrelated Python paths and user packages.
        # Only the extracted source tree is added to the isolated process.
        for args in (['verify_logic.py'],['build.py','--folder','output'],['ledger.py','output'],['edges.py']):
            subprocess.run([sys.executable,'-I','-B','-c',
                'import sys,runpy;sys.path.insert(0,sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")',
                str(root),*args],cwd=root,env=env,check=True)
    import numpy as np
    print(json.dumps(dict(platform=sys.platform,python=sys.version.split()[0],numpy=np.__version__,matched=check('expected.sha256')),sort_keys=True))
if __name__=='__main__':main()
