# SPDX-License-Identifier: Apache-2.0
"""Run one sequential GPU job. Reuse its CUDA context across locks and edits."""
from relock import experiment
from discrete import *
def stage(p,args):
    r,tag,tfile,stages,steps,beta,rate,conf,glob,warm,rounds=args
    experiment(p,r,tag,tfile,stages,steps,beta,rate,conf,glob,warm)
    flush()
    if (ROOT/'halt').exists():return
    if rounds:
        grid=Grid(p,*load(tag))
        grid.descent(tag+'g',rounds)
        del grid
    flush()
def main():
    p=Problem()
    for arg in sys.argv[1:]:
        if (ROOT/'halt').exists():return
        typ=(int,str,str,int,int,float,float,float,int,int,int)
        stage(p,tuple(t(a) for t,a in zip(typ,arg.split(','),strict=True)))
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
