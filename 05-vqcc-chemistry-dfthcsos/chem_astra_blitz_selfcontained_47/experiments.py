# SPDX-License-Identifier: Apache-2.0
"""Optional searches. Run after replay.py built the native libraries."""
from pathlib import Path
import os,subprocess,sys
from replay import run
from build38 import compile_one
from linear import CODED
os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
mode=sys.argv[1]
def py(*a):run(sys.executable,'-u',*a)
if mode=='k0':
    compile_one(('k0_probe','k0_probe.exe'));py('k0_probe.py')
elif mode=='points':
    compile_one(('erase','erase.exe'))
    ids=list(map(str,CODED))
    py('point_search.py','mixed',*ids)
    subprocess.run([str(Path('erase.exe').resolve()),'100000','schedule',*ids],cwd='mixed',check=True)
    py('terminal_sat.py','mixed',*ids)
    run('wsl.exe','-d','Ubuntu','--','bash','serialize.sh','inherited/guarded.npz','pointproof','mixed/compiled','generic')
elif mode=='generic':
    py('build38.py','solve')
elif mode=='raw':
    py('raw_angles.py',sys.argv[2])
    py('discover.py','fresh.npz','rawcheck','1',*map(str,range(15)))
    py('material.py','rawcheck')
    run('wsl.exe','-d','Ubuntu','--','bash','serialize.sh','rawcheck/factor.npz','rawproof','rawcheck')
    run('./avx_proof.exe','rawproof.proof_inputs')
elif mode=='guard':
    py('reguard.py',sys.argv[2])
else:raise ValueError('use generic, points, k0, guard or raw')
