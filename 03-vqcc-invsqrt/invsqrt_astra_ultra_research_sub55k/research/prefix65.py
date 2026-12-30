# SPDX-License-Identifier: Apache-2.0
"""Search transfer of a measured endpoint coordinate into the outgoing digit."""
from head65 import *
from time_span import Lin
import struct
def rows():
    v,u,r,s=cells(11)
    B={'q'+str(15+j): (v>>j)&1 for j in range(7)}
    B.update({'w'+str(i+9):sig for i,sig in s.items()})
    return B
def Xcols():
    return (['q21','q20','q19','q18','q17','w22'],['q18','w21','w22','w23','w24','w25'])
def prep():
    B=rows()
    with (BASE/'scratch/prefix65.bin').open('xb') as f:
        for inputs,name in zip(Xcols(),('w23','q19')):
            key=sum(B[n]<<j for j,n in enumerate(inputs))
            xx,ix,iv=np.unique(key,return_index=True,return_inverse=True)
            out=B[name][ix];assert np.array_equal(B[name],out[iv])
            V=0;T=0
            for i,j in zip(xx,out):
                V|=1<<int(i);T|=int(j)<<int(i)
            f.write(struct.pack('<QQ',V,T))
            print(name,len(ix),hex(V),hex(T))
if __name__=='__main__':prep()
