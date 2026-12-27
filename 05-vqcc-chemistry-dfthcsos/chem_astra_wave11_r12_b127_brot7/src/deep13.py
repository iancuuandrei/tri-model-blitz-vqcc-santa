# SPDX-License-Identifier: Apache-2.0
"""Lower copy count on a longer fit at (13,127,33)."""
from sweep import *
from weights import cuts,refit
from codefit import train_code
def run():
    init()
    optimize('p13extra1','d13int','hub',96,209,8,4.2e-7)
    clear()
    improve('d13int','d13beam',8,3.8e-7,5)
    clear()
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00205*np.outer(D,D)
    q,W,E=load_grid('d13beam')
    for c in (33,32,31):
        wc=cuts(q,W,E,c) if c<33 else W
        wc=refit(q,wc,E,target,2400,7.e-7)
        tag='d13c'+str(c)
        grid_save(tag,q,wc,E,M)
        clear()
        evaluate(tag,tag+'joint',prices=(.08,.21,.03,.16,.32),rounds=42)
if __name__=='__main__':run()
