# SPDX-License-Identifier: Apache-2.0
"""Regenerate the measured guarded family from its original numerical NPZ."""
from chain import *
from archive import package,sha
from checkmutations import run as negative
from auditdual import audit
from sparse_lift import attempt
from freeze import prep
from morecache import search
from emit import compile_folder
import os,subprocess,sys,shutil

def main():
    if not __debug__:raise SystemExit('Turn on Python assertions')
    assert sha('guarded.npz')=='aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'
    work=Path('network').resolve();work.mkdir()
    z,meta=symmetry('guarded.npz')
    stages={}
    # The seeds select draws, never a set of factors or a cached solution.
    def step(k,method,seed,prev=False):
        info=solve_step(z,k,work,[(method,seed)],prev)
        stages[k]=info
        return info
    step(2,'new',462101,True)
    step(3,'new',463104)
    step(4,'tri',77943)
    step(6,'old',420238,True)
    warm=[step(8,'old',422235,True),step(9,'old',423235),step(10,'old',424237)]
    np.savez(work/'left.npz',**z)
    def lift(k,src,tag,start):
        nonlocal z
        root=work/tag;out=work/(tag+'cache')
        if k==7:attempt(str(src),k,3,str(root))
        else:prep(str(src),str(root),k)
        before=Path.cwd()
        try:search(root,out,k,28,5,7,start,5)
        finally:os.chdir(before)
        shutil.copyfile(out/'coupled.plan',work/f'angle_k_{k}.plan')
        stages[k]=json.loads((out/'coupled.proof.json').read_text())
        z=dict(np.load(root/'factor.npz'))
    lift(7,work/'left.npz','sparse7',837)
    step(8,'new',468102)
    step(9,'old',423235)
    # The first ten fit provides the dead-cell initialization for the refit.
    first=step(10,'tri',79143)
    step(10,'old',424240)
    np.savez(work/'left10.npz',**z)
    lift(11,work/'left10.npz','sparse11',1237)
    step(12,'old',426235)
    step(13,'old',427235)
    step(14,'old',428235)
    np.savez(work/'final.npz',**z)
    from support38 import invert_order
    np.savez(work/'permuted.npz',angle_words=invert_order(z['angle_words']))
    for k in (0,1,5):
        subprocess.run([sys.executable,'-B','-u','all38.py',work/('permuted.npz' if k else 'final.npz'),work,str(k)],check=True)
        stages[k]=json.loads((work/f'report{k}.json').read_text())
    dump('generation.json',dict(steps=[stages[k] for k in range(15)],initializer=[*warm,first],
        gauge=meta['gauge'],raw=sha('guarded.npz')))
    compile_folder(work/'final.npz',[work],'release')
    package('release')
    dump('release.negative.json',negative('release'))
    audit('guarded.npz','release')
if __name__=='__main__':main()
