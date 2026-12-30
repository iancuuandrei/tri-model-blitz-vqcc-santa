# SPDX-License-Identifier: Apache-2.0
"""Independent all-integer checks for the externally suggested phase grids."""
from common import *
from itertools import combinations
def grid():
    out={}
    for b in (33,34,35,36,37,38):
        gap=1<<(64-b)
        c=Check()
        for x in chunks(65536):
            r,t=ref(x)
            h=((r+(gap>>1))>>int(64-b))<<int(64-b)
            c.update(x,h)
        out[b]=c.result(b-3)
        print(b,out[b]['min_margin'],out[b]['min_x'],out[b]['rotation_eq'],flush=True)
    # Precise domain of zero-tail code in the actual circuit.
    p=set();raw=set();hist={};count={}
    from cube_base import variant
    from words import get
    from norm_root import SMALL_N
    for x in chunks(65536):
        n=x.copy();k=np.zeros(len(n),I)
        for j in range(10):
            low=n<(1<<20);k+=low;n=np.where(low,n<<2,n)
        arr=(k<<2)|(n&3);raw.update(map(int,np.unique(arr)))
        if x[0]==1:k[:3]=8;n[:3]=SMALL_N
        arr=(k<<2)|(n&3);p.update(map(int,np.unique(arr)))
        bins,cnt=np.unique(arr,return_counts=True)
        for b,c in zip(bins,cnt):count[int(b)]=count.get(int(b),0)+int(c)
    print('zero-tail',sorted(raw),sorted(p),flush=True)
    # A full check of the integer-only sign recurrence. Only the odd
    # sublattice and pure fractional shift with no incoming data qualify.
    odd={}
    for m in (5,6,7):
        good=bad=0;cells=0
        for d in range((2<<m)+1,4<<m,2):
            s=set();cells+=1
            for y in range(-d+2,d,2):
                v=int(y<0);z=2*y+(2*v-1)*d
                assert z&1 and -d<z<d and ((z^d)>>1&1)==v and z not in s
                good+=1;s.add(z)
            for y in range(-d+1,d):
                v=int(y<0);z=2*y+(2*v-1)*d
                bad+=int(((z^d)>>1&1)!=v)
        odd[m]=dict(divisors=cells,odd_distinct=good,unrestricted_sign_errors=bad)
    write('wildref',dict(N=N,phase=out,zero_tail=dict(raw=sorted(raw),actual=sorted(p),hist=count),odd=odd))
if __name__=='__main__':grid()
