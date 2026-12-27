# SPDX-License-Identifier: Apache-2.0
"""Independent search with unrestricted earlier carry placements.
State = largest carry reached, current carries, measured carries.
Each uncomputation pays the dependent phase signs before losing its anchor.
"""
from functools import lru_cache
import heapq,math
from core import NW
@lru_cache(None)
def path(L,C):
    def settle(a,g,h):
        over=a&~((1<<(h+1))-1)
        end=(over&-over).bit_length()-1 if over else L+1
        mask=((1<<end)-1)^((1<<(h+1))-1)
        sub=g&mask
        wt=.5;bill=0
        while sub:
            k=sub.bit_length()-1
            r=k-h-1
            cost,_=NW._peb(r,C-a.bit_count()) or (None,None)
            if cost is None:return math.inf,0
            bill+=wt*cost
            wt*=.5;sub^=1<<k
        return bill,g&~mask
    begin=(0,0,0)
    best={begin:0}
    prev={}
    queue=[(0,begin)]
    threshold=math.inf
    while queue:
        d,node=heapq.heappop(queue)
        if best[node]!=d:continue
        f,a,g=node
        if d+L-f>threshold:continue
        if f==L and a==0:
            due,_=settle(a,g,0)
            if d+due<threshold:threshold=d+due;finish=node
            continue
        def put(st,z,m):
            cost=best[node]+z
            if cost>=best.get(st,math.inf):return
            best[st]=cost
            prev[st]=(node,m)
            heapq.heappush(queue,(cost,st))
        if a.bit_count()<C and f<L:
            for k in range(1,f+2):
                if a>>k&1 or g>>k&1 or (k>1 and not (a>>(k-1)&1)):continue
                put((max(f,k),a|1<<k,g),1,('place',k))
        for k in range(1,f+1):
            if k==f and f<L:continue
            if not (a>>k&1):continue
            due,left=settle(a,g,k)
            remove=k==1 or (a>>(k-1)&1)
            put((f,a^1<<k,left if remove else left|1<<k),due,('remove' if remove else 'ghost',k))
    if threshold==math.inf:return None,threshold
    seq=[]
    while finish!=begin:
        finish,m=prev[finish]
        seq.append(m)
        if m==('place',L):seq.append(('top',))
    seq.reverse()
    i=seq.index(('top',))
    seq[i],seq[i+1]=seq[i+1],seq[i]
    return tuple(seq),threshold+1
if __name__=='__main__':
    for C in range(2,7):
        for L in range(3,10):
            mv,cost=path(L,C)
            if mv is not None:assert NW.run_moves(L,C,list(mv)) is not None
            print(L,C,cost,NW.plan(L,C)[1],mv,flush=True)

