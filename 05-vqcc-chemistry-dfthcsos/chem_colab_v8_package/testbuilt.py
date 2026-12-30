from pathlib import Path
import os,subprocess,sys,shutil
D=Path.cwd()
T=D.parent/'native_test'
for f in D.glob('*.py'):shutil.copyfile(f,T/f.name)
for f in T.glob('build_*.dll'):
    name=f.name[6:].replace('bank_solver82.dll','bank_solver82_v2.dll')
    shutil.copyfile(f,T/name)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
subprocess.run([sys.executable,'-B','smoke_v8.py'],cwd=T,check=True)

