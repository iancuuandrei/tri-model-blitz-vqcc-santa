# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os,json,hashlib,sys,subprocess
assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TMP=os.getcwd(),TEMP=os.getcwd())
def run(*args):
    subprocess.run([sys.executable,'-B','-u',*args],check=True)
run('native.py',*'bipolar cuts discover_47_spaces finish keeper narrow pad rank_completion relation sieve solve_47_walsh subalgebra wide38'.split())
run('release.py')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('release').iterdir()}
hashes['release.zip']=hashlib.sha256(Path('release.zip').read_bytes()).hexdigest()
assert hashes==json.loads(Path('expected.json').read_text())
print('Byte-identical archive and members',hashes['release.zip'],flush=True)
