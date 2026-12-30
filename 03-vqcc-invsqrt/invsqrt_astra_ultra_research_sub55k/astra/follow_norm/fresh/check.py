# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Run the clean build and its independent checks in bounded fresh processes."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parent
def env():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[k]='1'
    (ROOT/'tmp').mkdir(exist_ok=True)
    for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(ROOT/'tmp')
    os.environ['QHDL_WORK']=str(ROOT/'tmp/qhdl')
    os.environ['QHDL_INVSQRT_REF_CACHE']=str(ROOT/'tmp/reference.npz')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if os.name=='posix':
        import resource
        h=resource.getrlimit(resource.RLIMIT_AS)[1]
        k=960*1024**2
        resource.setrlimit(resource.RLIMIT_AS,(k if h<0 else min(k,h),h))
def one(args):
    import runpy
    sys.path.insert(0,str(ROOT))
    if os.name=='nt':import memory_limit
    sys.argv=args
    runpy.run_path(str(ROOT/args[0]),run_name='__main__')
    if os.name=='posix':
        import resource
        print(args[0],'maxrssKiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def checks(proof):
    jobs=[['rebuild.py','manifest'],['build.py'],['ledger.py','output'],
          ['rebuild.py'],['verify_logic.py'],['edges.py']]
    if proof:
        if not Path(os.environ.get('QHDL_SCRIPTS',''),'qhdl_bitsim.py').is_file():
            raise SystemExit('The optional exhaustive proof requires QHDL_SCRIPTS with qhdl_bitsim.py')
        jobs.extend([['branches.py','output/invsqrt.kmx'],['proof_rewrites.py','output'],
                     ['domain.py','output'],['audit_cost.py','output']])
    for args in jobs:
        print('Running',*args,flush=True)
        subprocess.run([sys.executable,'-I','-B',str(Path(__file__).resolve()),'--one',*args],cwd=ROOT,check=True)
if __name__=='__main__':
    os.chdir(ROOT)
    env()
    if sys.argv[1:2]==['--one']:one(sys.argv[2:])
    else:
        assert sys.argv[1:] in ([],['--proof'])
        checks('--proof' in sys.argv)
