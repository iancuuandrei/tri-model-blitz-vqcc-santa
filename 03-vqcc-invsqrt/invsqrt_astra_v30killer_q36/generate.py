# SPDX-License-Identifier: Apache-2.0
"""Entrypoint for an isolated, fully regenerated Q36 circuit and its proof."""
import os,subprocess,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Assertions must be enabled')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
for key in ('TEMP','TMP','TMPDIR'):os.environ[key]=str(ROOT/'tmp')
def main():
    for dr in ('tmp','analysis','output'):
        path=ROOT/dr
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f'{path} must be empty. Extract a new copy of the source archive.')
        path.mkdir(exist_ok=True)
    subprocess.run(['g++','-std=c++17','-O3','-static','-shared','screen.cpp','-o','tmp/screen.dll'],check=True)
    import derive
    derive.derive()
    from calibrate import fit
    fit()
    from build import build
    build('output')
    from proof import prove
    prove('output')
    for f in ('output/invsqrt.kmx','output/invsqrt.kmb'):
        print(f,hashlib.sha256((ROOT/f).read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()

