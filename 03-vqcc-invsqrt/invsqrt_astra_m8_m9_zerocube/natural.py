# SPDX-License-Identifier: Apache-2.0
"""Retain the four natural exponent wires and avoid the two classification circuits."""
from select_profiles import select
def run():
    for m,cr,lst in [
        (8,1,[(9,0,2),(9,1,3),(8,1,3),(9,0,1),(8,0,2),(9,1,4),(9,1,2)]),
        (8,0,[(9,0,0),(9,1,1),(9,0,-1),(8,1,0),(8,1,1),(8,1,2),(9,1,2)]),
        (9,0,[(8,0,1),(8,0,2),(8,1,2),(8,1,3),(9,0,2),(8,0,0)]),
        (9,1,[(8,0,1),(8,0,2),(8,1,2),(8,1,3),(8,1,4),(8,0,0)]),
        (10,0,[(7,0,2),(7,0,1),(8,0,2),(8,1,2)]),
        (10,1,[(6,0,2),(7,0,1),(8,0,2),(8,1,2)])]:
        try:
            rows=[(L,g,off,mo,'0000') for L,g,off in lst for mo in [0,4]]
            if not select(m,cr,rows,variant='n'):
                select(m,cr,rows,f1=6,f2=3,variant='n')
        except Exception:
            import traceback; traceback.print_exc()
if __name__=='__main__':run()
