"""One-command local reproduction. No network or competition submissions."""
from pathlib import Path
import tempfile,hashlib,sys,os,json,subprocess
here=Path(__file__).resolve().parent
def sha(f):
    m=hashlib.sha256()
    with Path(f).open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):m.update(b)
    return m.hexdigest()
def read(file):return json.loads((here/file).read_bytes())
def step(*cmd):
    print(' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=here,check=True)
def py(*args):step(sys.executable,'-B',*args)
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
    base=read('circuit.json')
    ref=read('domain.json')
    ref_legal=read('inputs.json')
    header=read('leading.json')
    if (here/'invsqrt.kmb').exists() and sha(here/'invsqrt.kmb')!=base['sha256']:
        raise RuntimeError('Existing KMB differs from this build. Extract a clean copy.')
    for tool in ('compile','audit','readback'):
        step('g++','-std=c++20','-O3','-march=native','-Wall','-Wextra',tool+'.cpp','-o',tool+'.exe')
    py('data.py')
    assert read('inputs.json')==ref_legal
    step(here/'compile.exe')
    step(here/'audit.exe')
    for j in range(13,0,-2):assert sha(here/f'pair{j:02}.map')==ref['gate_maps'][str(j)]
    py('lead_pair.py')
    assert read('leading.json')==header
    if '--quick' in sys.argv:py('replay_pairs.py','--quick')
    else:
        py('replay_pairs.py')
        assert read('domain.json')==ref
    assert read('cost.json')==ref['cost']
    py('emit.py')
    assert read('circuit.json')==base
    py('test_binary.py')
    print('PASS',sha(here/'invsqrt.kmb'),base['score'],flush=True)
if __name__=='__main__':main()
