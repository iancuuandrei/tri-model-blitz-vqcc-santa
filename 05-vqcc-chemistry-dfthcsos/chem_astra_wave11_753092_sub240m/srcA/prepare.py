# SPDX-License-Identifier: Apache-2.0
"""Generate matrix decompositions for the five-word table without sign-only folding."""
from chain import *
import subprocess
def main():
    z=dict(np.load('guarded.npz'))
    w=z['angle_words'];orig=w.copy()
    work=Path('plans');work.mkdir(exist_ok=True)
    stats=[]
    starts={2:462101,3:463104,4:77943,6:420238,8:468102,9:423235,10:424240,12:426235,13:427235,14:428235}
    for k in CODED:
        tt=time.time()
        seed=starts[k]
        methods=[('new' if seed>=460000 else 'old' if seed>=410000 else 'tri',seed)]
        info=solve_step(z,k,work,methods+scan(k,4),k-1 not in CODED)
        stats.append(info)
        print(k,info['ccx'],round(time.time()-tt,2),flush=True)
        np.savez(work/'angles.npz',**z)
    assert np.array_equal(w>>6^((w>>5)&1),orig>>6^((orig>>5)&1))
    dump('raw-costs.json',stats)
    subprocess.run([sys.executable,'-B','-u','all38.py',work/'angles.npz',work,'0','1','5','7','11'],check=True)
if __name__=='__main__':main()
