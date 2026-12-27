# SPDX-License-Identifier: Apache-2.0
"""Start in a new source-only extraction. Verify data before generating any training arrays."""
import os,sys,hashlib,subprocess,time,json
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ.update(TEMP=str(base),TMP=str(base),CUDA_CACHE_PATH=str(base/'.cuda'),
    TORCHINDUCTOR_CACHE_DIR=str(base/'inductor'),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=str(base/'math27'),
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
sys.path.insert(0,str(base/'math27'))
def run(*opts,cwd=base):
    print(time.asctime(),*map(str,opts),flush=True)
    subprocess.run([sys.executable,'-B','-u',*opts],cwd=cwd,check=True)
def cold():
    from metrics import screen
    from raw import OFF
    assert not any(base.glob('*.npz')) and not (base/'density.npy').exists()
    checked=screen(OFF.parents[1])
    print('official',checked,flush=True)
    run('math27/raw.py')
    run('math27/density.py')
    run('expand.py')
    subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv'],check=True)
    try:
        run('hierarchy.py')
    except subprocess.CalledProcessError as err:
        if (err.returncode & 0xFFFFFFFF)!=0xC0000005:raise
        print('Native Windows access violation, retrying from this extraction’s expanded seed',flush=True)
        run('hierarchy.py')
    run('longfit.py','end1','long')
    subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-static','-shared','math27/one.cc','-o','one.dll'],check=True)
def rounded():
    os.environ.pop('LOCAL_QAT_RETRY',None)
    if (base/'absfull-resume.npz').exists():
        raise ValueError('Run the rounding step in a new extraction.')
    try:
        run('secondary.py')
    except subprocess.CalledProcessError as err:
        if (err.returncode & 0xFFFFFFFF)!=0xC0000005:raise
        os.environ['LOCAL_QAT_RETRY']='1'
        run('secondary.py')
        os.environ.pop('LOCAL_QAT_RETRY',None)
    polish_words()
def polish_words():
    run('math27/polish.py','absfull:bestedit:9:1.15e-5')
def solveone():
    run('complete.py','bestedit','.21')
def circuits(src,name):
    run('native.py','cuts','relation','pad','finish','subalgebra','discover_47_spaces','solve_47_walsh',cwd=base/'compiler')
    run('compiler/coldbuild.py',src+'.npz',name)
def compare(name,ref):
    folder=base/'compiler'
    actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/name).iterdir() if p.is_file()}
    expected=json.loads(Path(ref).read_text())
    archive=hashlib.sha256((folder/(name+'.zip')).read_bytes()).hexdigest()
    assert len(actual)==16 and actual==expected['sha256']
    assert archive==expected['zip_sha256']
    report=dict(matched=16,member_sha256=actual,archive_sha256=archive,archive_match=True)
    (base/'rebuild.json').write_text(json.dumps(report,indent=2))
    print('IDENTICAL',name,16,archive,flush=True)
if __name__=='__main__':
    for op in sys.argv[1:] or ['cold','rounded','one','compile']:
        if op=='cold':cold()
        elif op=='rounded':rounded()
        elif op=='polish':polish_words()
        elif op=='one':solveone()
        elif op=='compile':circuits('bestedit-table','research')
        elif op=='measure':
            run('metrics.py','best-official','long-continuous','direct=long-continuous=absolute18','grid=absfull=.21','grid=bestedit=.21','bestedit-measured','bestedit-table')
            run('floor.py','bestedit-table')
            run('blockfloor.py','bestedit-table')
            run('invariance.py','bestedit-table')
        elif op=='receipts':run('receipt.py','research','best-official.json','bestedit-table')
        elif op.startswith('compare='):compare('research',op.split('=',1)[1])
        else:raise ValueError(op)
