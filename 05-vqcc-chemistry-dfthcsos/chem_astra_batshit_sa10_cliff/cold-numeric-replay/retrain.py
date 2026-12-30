# SPDX-License-Identifier: Apache-2.0
"""Native Windows training from the two required official inputs only. Run in an isolated copy."""
import os,subprocess,sys
from pathlib import Path
assert __debug__
os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),CUDA_CACHE_PATH=str(Path.cwd()/'.cuda'),
    PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
    CUBLAS_WORKSPACE_CONFIG=':4096:8')
def run(*a):
    print('Running',*a,flush=True)
    subprocess.run([sys.executable,'-u','-B',*a],check=True)
if __name__=='__main__':
    run('raw.py')
    run('prepare.py')
    run('-c','from launch import run;run(3,316,139,8700,445)')
    run('cone.py','r3b316c139')
    run('wide_diagnostics.py','r3b316c139_s3')
    run('promote.py','r3b316c139_s3:13','r3b316c139_s3:12')
    run('roundwide.py')
    run('allchecks.py')

