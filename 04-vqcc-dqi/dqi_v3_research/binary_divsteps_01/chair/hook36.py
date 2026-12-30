# SPDX-License-Identifier: Apache-2.0
from delayed36 import *
def hook():
    data=read(ROOT/'receipts/delayed.json')['VERIFIED']['best']['plan']
    nz=(1<<64)-2
    cur=list(X);found=[]
    for i,step in enumerate(data):
        z=ls(cur,step['a'])&ls(cur,step['b'])
        post=cur+[z]
        v=[ls(post,row) for row in step['update']]
        for t in range(len(step['erase'])+1):
            wires=v[:len(v)-t]
            m=matrix(q2(wires));r,tags=reduce_by(m,nz)
            if not r:found.append(dict(gate=i,retired=t,live=len(wires),mask=tags,cost=tags.bit_count(),rank=len(m)))
        cur=v[:len(v)-len(step['erase'])]
    assert cur==Y
    return sorted(found,key=lambda v:v['cost'])
if __name__=='__main__':print('VERIFIED',hook())
