# SPDX-License-Identifier: Apache-2.0
"""Fresh native Windows synthesis. No plans, circuits or solver output as inputs."""
from pathlib import Path
import subprocess,os,sys,hashlib
from native import compile_native
def run(*a,env=None):
    subprocess.run([sys.executable,'-u',*a],env=env,check=True)
if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    assert __debug__ and sys.platform=='win32'
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    assert hashlib.sha256(Path('inherited/guarded.npz').read_bytes()).hexdigest()=='aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'
    for d in ('final47','baseline38','tuned38'):
        if Path(d).exists():raise RuntimeError('Use an empty extraction for the replay: '+d)
    compile_native(['relation_47','relation','cuts','subalgebra','libpad','libnarrow','libfinish','prove512'])
    run('solve47.py','final47','3151','15')
    run('solve143.py','baseline38','4','0','1',env=dict(os.environ,ANGLE_INPUT='inherited/guarded.npz'))
    run('solve143.py','tuned38','4','5','7','11',env=dict(os.environ,ANGLE_INPUT='final47/factor.npz'))
    print('Native generation complete')
