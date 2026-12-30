from env_local import *
from itertools import *
from collections import Counter
def match(pos,allowed):
    if not pos:yield [];return
    i=pos[0]
    for j in pos[1:]:
        if (i,j) not in allowed:continue
        for z in match([s for s in pos[1:] if s!=j],allowed):yield [(i,j)]+z
def family(L=11,x=None,K=9):
    for size in ([x]if x is not None else range(1,L//2+1)):
        for ss in combinations(range(L),size):
            color=[int(i in ss) for i in range(L)]
            valid={(i,j) for i,j in combinations(range(L),2) if all(color[i+k]!=color[j+k] for k in range(min(K+1,L-j)))}
            fixed=[i for i in range(L) if not color[i] and all(color[i+k]==color[i]for k in range(min(K+1,L-i)))]
            for pad in combinations(fixed,L-2*size):
                for m in match([i for i in range(L)if i not in pad],valid):
                    yield color,m
def probl(color,matching,K=9):
    L=len(color)
    left=[i for i in range(L)if not color[i]];right=[i for i in range(L)if color[i]]
    out=[[],[]];sels=[0]*len(matching)
    for k in range(K+1):
        inputs=list(range(L-k))+[-1]*k
        for j,(a,b) in enumerate(matching):
            swap=(color[a]!=color[a+k])if inputs[a]>=0 else False
            if swap:inputs[a],inputs[b]=inputs[b],inputs[a];sels[j]|=1<<k
        for side,group in enumerate([left,right]):
            p=tuple(group.index(inputs[i]+k)if inputs[i]>=0 else -1 for i in group)
            out[side].append(p)
    return [[(*e,s)for e,s in zip(matching,sels)],left,right,out]
if __name__=='__main__':
    for n in (10,11):
        xs=list(family(n)); print(n,len(xs),Counter(''.join(map(str,v))for v,h in xs))
        for c,h in xs[:4]:print(c,h,probl(c,h)[3])

