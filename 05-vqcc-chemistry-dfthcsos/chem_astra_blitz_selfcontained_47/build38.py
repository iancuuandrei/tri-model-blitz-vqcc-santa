# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os,subprocess,sys
import concurrent.futures as cf
def compile_one(x):
    cc,out=x
    args=['g++','-std=c++20','-march=native','-O3','-static','-Wl,--stack,33554432']
    if out.endswith(('.so','.dll')):args+=['-shared','-Wl,--export-all-symbols']
    if cc=='avx_proof':args+=['-fno-strict-aliasing']
    subprocess.run(args+[cc+'.cc','-o',out],check=True)
if __name__=='__main__':
    os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with cf.ThreadPoolExecutor(4) as pool:
        if 'solve' not in sys.argv:
            list(pool.map(compile_one,zip('inherited/cuts subalgebra narrow finish pad relation'.split(),'cuts.so subalgebra.so libnarrow.so libfinish.so libpad.so relation.exe'.split())))
        if 'compile' not in sys.argv:
            Path('generic').mkdir(exist_ok=True)
            def run(k):
                with open(f'generic/{k}.log','w') as log:
                    subprocess.run([sys.executable,'-u','solve143.py','generic','4',str(k)],stdout=log,stderr=subprocess.STDOUT,check=True)
            list(pool.map(run,[0,1,5,7,11]))
