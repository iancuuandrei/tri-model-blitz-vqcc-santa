# SPDX-License-Identifier: Apache-2.0
"""Construct a matching rational 36-piece witness before finite quotient flooring."""
from pade import *
def robust(count=36,F=35,g=4):
    bins=list(geometric(count));tab=nearest_table(bins,F,'minimax',g)
    edges=np.array([i for i,j,b in bins],I)
    seen=Check();margin=1<<65
    for x in chunks():
        target,tol=ref(x)
        n,k=mantissa(x)
        j=np.searchsorted(edges,n,side='right')-1
        z=phase((j,n-edges[j],k),tab,F,g)
        err=np.abs((z-target).view(I))
        # R = A - 1/2 + B/D. The difference to floor(A+B/D) is <=1/2.
        # An additional 1 tick is reserved for final rounding.
        t=tol-err-(1<<(53-F+k))-1
        i=int(t.argmin())
        if int(t[i])<margin:margin=int(t[i]);worst=int(x[i])
        seen.update(x,z)
    assert margin>0
    return dict(count=count,lower_margin=margin,witness=worst,F=F,guard=g,edges=edges.tolist()+[bins[-1][1]],
                rows=tab.tolist(),rounded=seen.result())
if __name__=='__main__':
    d=robust()
    print(d['lower_margin'],d['witness'])
    write('pade_36_real',d)
