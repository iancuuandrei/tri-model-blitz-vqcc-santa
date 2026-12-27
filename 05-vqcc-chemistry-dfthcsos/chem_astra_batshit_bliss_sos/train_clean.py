# SPDX-License-Identifier: Apache-2.0
"""Start a new fit using Google's checked FCIDUMP and fixed shift as the only numerical inputs."""
import os,sys,subprocess
from pathlib import Path
for name in 'OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS'.split():
    os.environ[name]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_PATH=str(Path.cwd()/'cache'),
                  TEMP=os.getcwd(),TMP=os.getcwd(),CUBLAS_WORKSPACE_CONFIG=':4096:8')
def run(*args):
    print('Running',args,flush=True)
    subprocess.run([sys.executable,'-B','-u',*args],check=True)
if __name__=='__main__':
    if not sys.flags.optimize==0:raise RuntimeError('Assertions required')
    assert set(sys.argv[1:])<={'--reuse-checked-reference'}
    if '--reuse-checked-reference' not in sys.argv:
        run('raw.py')
    run('-c',"from starts import stage; stage(3,381,138,442,8000,'r3')")
    run('-c',"""from regularize import regstage,trial
regstage('r3','sparse3',1.8e-7,4100,2.e-5)
regstage('sparse3','sparse3b',4.5e-7,3900,9.e-6)
regstage('sparse3b','sparse3c',1.45e-6,5200,4.e-6)
trial('sparse3c','l3c_10',10,False,155,900,8.e-8)
""")
    run('discrete.py','l3c_10:disc10c:10:4:5e-8')
    run('scale.py','disc10c-b10:10')
    run('rotate.py','disc10c-b10-s:10:112')
    run('canonical.py','disc10c-b10-s-gauge','10','clean')
    import hashlib
    print('Final SHA256',hashlib.sha256(Path('clean.npz').read_bytes()).hexdigest())
