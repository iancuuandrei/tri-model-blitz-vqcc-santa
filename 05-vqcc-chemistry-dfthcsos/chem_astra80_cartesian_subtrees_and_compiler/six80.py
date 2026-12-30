# SPDX-License-Identifier: Apache-2.0
"""J=6 has 36 payload bits, even when the matched-width comparisons use only 30."""
from partial80 import *
def configurations36():
    for a,j,m,t,e,b,c in configs():
        if j==6 and m==30:
            yield a,j,36,t,e,b,c
if __name__=='__main__':
    for args in configurations36():
        trial(*args)
        if args[5]!=6:improve(*args)
    check()
