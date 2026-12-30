# SPDX-License-Identifier: Apache-2.0
"""CPU continuation from the saved RTX LM state, followed by a separate seven-bit lock."""
from cpu_cold import *
from hostlock149 import lock
from common import ROOT
def run():
    with np.load(ROOT/'runs/last.npz') as z:x=join(z['u'],z['w'])
    seed=149
    best=1.e6
    for i,(beta,nstep,cg) in enumerate([(2.0e-7,5,20),(9e-8,6,24),(5e-8,7,26)]):
        x=solve(x,beta,nstep,'LM'+str(i),seed,cg)
        u,w=split(x)
        wc,o,m=C.correct(u,w,iterations=650,spin=100)
        y=tensors(u,wc)
        ec=1000*np.linalg.norm(y.T@y-M)
        log('CPUcontinuous',j=i,error=ec,**m)
        if ec<best:
            best=ec
            tree=np.asarray(json.loads(Path('inputs/tree139.json').read_text())['edges'])
            np.savez('inputs/CPU15.npz',U=u,W=wc,H2_I=o,tree_edges=tree)
    lock('CPU15',50,18)
if __name__=='__main__':run()

