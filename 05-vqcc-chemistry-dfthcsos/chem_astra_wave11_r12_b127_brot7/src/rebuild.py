# SPDX-License-Identifier: Apache-2.0
"""Wave 11. Build the reference from an empty directory on the original Windows stack."""
from pathlib import Path
import os,subprocess,sys,hashlib,time,json
src=Path(__file__).resolve().parent
base=src.parent
work=base/'work'
logs=base/'logs'
work.mkdir(exist_ok=True)
logs.mkdir(exist_ok=True)
os.environ.update(TEMP=str(work),TMP=str(work),CUDA_CACHE_PATH=str(work),TORCHINDUCTOR_CACHE_DIR=str(work/'inductor'),
                  PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(src),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUTF8='1',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
os.environ.setdefault('DFTHCSOS',r'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos')
def run(name,opts='',log=None,**env):
    args=[sys.executable,'-B','-u',str(src/(name+'.py')),*opts.split()]
    print(time.asctime(),name,opts,flush=True)
    with open(logs/((log or name)+'.log'),'wb') as f:
        subprocess.run(args,cwd=work,env={**os.environ,**env},stdout=f,stderr=subprocess.STDOUT,check=True)
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stage(op):
    if op=='inputs':
        if list(work.glob('*.npz')) or list(work.glob('*.npy')):raise RuntimeError('Start from a fresh extraction')
        run('verify_inputs','before','before')
        run('raw')
        run('density')
        subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-static','-shared','-Wl,--export-all-symbols',str(src/'one.cc'),'-o','one.dll'],cwd=work,check=True)
    else:raise ValueError(op)
