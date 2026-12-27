# SPDX-License-Identifier: Apache-2.0
"""Cold rebuild from a single input NPZ and the official reference package."""
from pathlib import Path
import hashlib,sys,subprocess,json,os,zipfile
assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='',TMP=os.getcwd(),TEMP=os.getcwd(),PYTHONDONTWRITEBYTECODE='1',
    OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
def check(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*a):
    subprocess.run([sys.executable,'-B','-u',*a],check=True)
isA=Path('guarded.npz').is_file()
name='guarded' if isA else 'green'
expected=json.loads(Path('expected.json').read_text())
assert check(name+'.npz')==expected['input']
assert not Path('plans').exists() and not Path('best').exists(), 'extract into a new directory'
run('refit.py',name)
assert check(name+'.weights.npz')==expected['weights']
if isA:
    run('native.py',*'cuts subalgebra narrow relation pad finish solve_47_walsh discover_47_spaces bipolar rank_completion sieve'.split())
    run('prepare.py')
    run('guard.py')
else:
    run('native.py','planes','cuts')
    run('run.py')
run('proof.py')
assert check('best.zip')==expected['zip']
with zipfile.ZipFile('best.zip') as f:
    assert {p:hashlib.sha256(f.read(p)).hexdigest()for p in f.namelist()}==expected['members']
print('COLD BUILD REPRODUCED ALL MEMBERS AND ARCHIVE',expected['zip'])
