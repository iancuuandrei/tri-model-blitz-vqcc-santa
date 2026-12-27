# SPDX-License-Identifier: Apache-2.0
"""Ablate dead-cell completion on the guarded source extraction after a build.
The no-edit branch uses the same sign gauge, pool and staged plane search.
The sparse lifts require edits and are replaced by ordinary 3+8 synthesis."""
from chain import *
import subprocess,sys,os
from support38 import invert_order
from emit import compile_folder
from archive import package
from checkmutations import run
from auditdual import audit
from concurrent.futures import ThreadPoolExecutor
def main():
    root=Path('fixed_search').resolve();root.mkdir()
    z,_=symmetry('guarded.npz')
    np.savez(root/'fixed.npz',**z)
    np.savez(root/'permuted.npz',angle_words=invert_order(z['angle_words']))
    def fit38(k):
        source=root/('permuted.npz' if k in (1,5) else 'fixed.npz')
        subprocess.run([sys.executable,'-B','-u','all38.py',source,root,str(k)],check=True)
    records=[]
    with ThreadPoolExecutor(max_workers=2)as tp:
        jobs=[tp.submit(fit38,k)for k in (1,5,7,11,0)]
        for k in CODED:
            t=Dataset(z['angle_words'],k)
            assert all(not x for x in t.holes)
            best=None
            for i in range(4):
                r=optimize_trial(t,77143+200*k+i)
                if r is not None and (not best or len(r['terms'])<len(best['terms'])):best=r
            if best is None:raise RuntimeError(('no fit',k))
            assert not best['edits']
            out=encode(z['angle_words'],best,root/f'angle_k_{k}.plan',save=False)
            out.update(groups=best['groups'],seed=best['seed'])
            records.append(out)
            print(k,out['ccx'],[g['products']for g in best['groups']],flush=True)
        for job in jobs:job.result()
    dump('fixed.search.json',records)
    compile_folder(root/'fixed.npz',[root],'fixed')
    package('fixed')
    dump('fixed.negative.json',run('fixed'))
    audit('guarded.npz','fixed')
    assert json.loads(Path('fixed.audit.json').read_text())['edits_after_gauge']==0
if __name__=='__main__':main()
