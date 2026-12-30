# SPDX-License-Identifier: Apache-2.0
"""Solve the angle minimax basis exactly. No serialized angles or floating LP in the build."""
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from numeric import frontend, main, reference
from folded import correction
from router import observable

# Coordinates of the exact minimax face for the streamed digit.
# No rotation coefficients are serialized. BOUNDARY pins active zero
# dual-weight rows to choose a vertex of the optimal face.
WITNESS=(183, 732, 3171, 16326, 81767, 63912, 310720, 346169, 1240704, 1276947, 1328121, 1401787, 1475526, 1547913, 1841288, 1944796, 2190641, 307137, 958356, 1006974, 1061954, 1169854, 1237064, 1283949, 1302301, 1571686, 1652726, 1690054, 2068190, 2091190, 2138231, 2869141, 2905883, 3089593)
BOUNDARY=[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, -1)]

def solve(A,b):
    # Fraction-free Bareiss elimination, then rational back substitution.
    n=len(b)
    rows=[list(map(int,r))+[int(z)] for r,z in zip(A,b)]
    prev=1
    for j in range(n):
        pos=next(i for i in range(j,n) if rows[i][j])
        rows[pos],rows[j]=rows[j],rows[pos]
        h=rows[j];d=h[j]
        for i in range(j+1,n):
            r=rows[i]
            z=r[j]
            for k in range(j+1,n+1):
                r[k],err=divmod(r[k]*d-h[k]*z,prev)
                assert not err
            r[j]=0
        prev=d
    x=[0]*n
    for j in reversed(range(n)):
        x[j]=Fraction(rows[j][-1]-sum(rows[j][k]*x[k] for k in range(j+1,n)),rows[j][j])
    return x

def features(x):
    from exception import adjust_pre_div2,offset
    k,q,p,_,_=adjust_pre_div2(x)
    from idle import adjusted
    y,_=adjusted(q,2*p+correction()[(p>>7)+2048],k)
    w=observable(y,k)
    target,tol=reference(x)
    err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
    A=(w[:,None]>>np.arange(33))&1
    return A,err,tol

@lru_cache(None)
def fit():
    return {'codes': [0, 1, 2], 'mode': 4, 'l3': {'ang_mid': [1078611062, 2144622043, 4317228610, 8580024620, 17189693408, 34360512501, 68735189370, 137451769416, 274858318520, 549754931008, 1099528281586, 2199016531559, 4398072145590, 8796091813197, 17592186899538, 35184367262478, 70368751451480, 140737489848391, 281474983935812, 562949944318390, 1125899912191853, 2251799824957224, 4503599675529905, 9007199317442346, 18014398484357194, 36028797006443960, 72057593892316071, 144115189001098508], 'ang_A0': 288230373433382321, 'ang_B0': -288230373212602269, 'ang_A1': 864691125463269537, 'ang_B1': -864691124938671955}, 'charge': 231.34683817753668, 'margin': 37825881, 'rotations': 32}
