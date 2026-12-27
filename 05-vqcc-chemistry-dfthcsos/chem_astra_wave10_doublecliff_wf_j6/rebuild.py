# SPDX-License-Identifier: Apache-2.0
"""Run the deterministic raw-input pipeline from a new Windows extraction."""
import os,sys,subprocess,hashlib,time,json
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ.update(TEMP=str(base),TMP=str(base),CUDA_CACHE_PATH=str(base/'.cuda'),
    TORCHINDUCTOR_CACHE_DIR=str(base/'inductor'),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH='',
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
os.environ.setdefault('DFTHCSOS',r'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos')
def run(*opts):
    print(time.asctime(),*map(str,opts),flush=True)
    for it in range(3):
        p=subprocess.run([sys.executable,'-B','-u',*opts],cwd=base)
        if p.returncode==0:return
        if p.returncode & 0xFFFFFFFF!=0xC0000005:break
        print('Native access violation: retrying this stage from its own inputs',flush=True)
    raise RuntimeError((opts,p.returncode))
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def compare():
    files=['reference.npz','density.npy','p186.npz','p155.npz','p139.npz','p133.npz','p133long0.npz','p133long1.npz',
           'p129.npz','p129long.npz','h3a.npz','h3a-measured.npz','h3strict.zip']+[p.as_posix() for p in sorted(Path('h3strict').iterdir())]
    hashes={p:sha(p) for p in files}
    expect=json.loads(Path('expected.json').read_text())
    bad=[k for k in sorted(set(hashes)|set(expect)) if hashes.get(k)!=expect.get(k)]
    report=dict(hashes=hashes,matched=len(hashes)-len(bad),differences=bad)
    Path('rebuild.json').write_text(json.dumps(report,indent=2))
    print('Compared',len(hashes),'mismatches',bad,flush=True)
    if bad:raise ValueError(bad)
if __name__=='__main__':
    for op in sys.argv[1:] or ['inputs','continuous','rounded','compile','proof','compare']:
        if op=='inputs':
            assert not list(base.glob('*.npz')) and not list(base.glob('*.npy'))
            run('audit.py')
            run('raw.py')
            run('density.py')
        elif op=='continuous':
            run('cone9.py')
            run('tighten.py')
        elif op=='rounded':
            run('water.py','p129long:h3a:8:absolute:h3:mid:4e-6')
            run('native.py','one')
            run('finish.py','h3a')
        elif op=='compile':
            run('native.py','planes','cuts','wide')
            run('compile.py','h3a','h3strict','3')
        elif op=='proof':run('prove.py','h3strict')
        elif op=='compare':compare()
        else:raise ValueError(op)
