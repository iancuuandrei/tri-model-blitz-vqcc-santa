# SPDX-License-Identifier: Apache-2.0
"""Relax the whole grid around its current basin and recool. Compare in FP64."""
from thermal import *
def cycles(src,dst,spec):
    M,A,G,D=reference()
    q,W,E=load_grid(src)
    best=exact(q,W,E,M)
    for k,arg in enumerate(spec):
        knee,num,inner=arg.split(':')
        z,w=cool(M,D,q,W,E,dst+str(k),int(num),int(inner),float(knee),2.2e-7,9.,550)
        err=exact(z,w,E,M)
        if err<best:
            best=err
            q,W=z,w
        grid_save(dst,q,W,E,M)
        clear()
if __name__=='__main__':
    init()
    cycles(sys.argv[1],sys.argv[2],sys.argv[3:])
