from itertools import combinations
import numpy as np
from survey import *
from decisions import synth
from prefix import anf
from logic import factors
from program import CP
from vendor.invsqrt_fk_minand_sb import encode,extract,Solver,evaluate

def signed_cube():
    a=np.arange(32)
    cb=pieces(5)[-1][::128]
    x=[((a^(a>>4)*15)>>i)&1 for i in range(5)]
    for shift in range(8):
        syms=[]
        for i in range(3):
            y=(cb//2+shift)>>i&1
            q=anf(x,y,dmax=5)
            cost=len(factors(q)[1]) if max(map(len,q))<=2 else 'x'
            syms.append((max(map(len,q)),cost))
        print(shift,syms)
    for i in range(3):
        y=(cb//2+4)>>i&1
        print(i,anf(x,y,5),flush=True)
    y=cb&1
    print('low',anf(x,y),flush=True)
    # Search shared functions with the outputs ordered directly, by topology.
    for i in range(3):
        y=(cb//2+4)>>i&1
        for k in range(1,6):
            p=synth(x,y,k,limit=50000)
            if p: print(i,k,p,flush=True);break
if __name__=='__main__':signed_cube()

