from pathlib import Path
import numpy as np
from collections import Counter
import json
d=Path(__file__).parent
rows=np.load(d.parent/'reciprocal/state5.npy',mmap_mode='r')
D,P,q,k,y,tail=rows.T
D=D^np.maximum(k-7,0)^((k==9).astype(np.int32))
def census():
    for p in range(10):
        shift=20-2*p
        a=((q-32)<< (1+2*p))|((D>>shift)&((2<< (2*p))-1))
        v=np.unique((a<<1)|((D>>(shift-1))&1))
        print(p,'input addresses',len(np.unique(a)),'inc output',len(v),'span used',np.bincount(a).max(),flush=True)
    for p in range(7,10):
        sub=(D>> (20-2*p))
        for n in range(1,7):
            a=((q-32)<<(1+2*p-n))|((sub>>n)&((1<<(1+2*p-n))-1))
            groups=np.bincount(a)
            v=np.unique((a<<n)|(sub&((1<<n)-1)))>>n
            print(p,n, 'max',int(np.bincount(v).max()),'avg',len(v)/len(np.unique(v)))
if __name__=='__main__':census()

