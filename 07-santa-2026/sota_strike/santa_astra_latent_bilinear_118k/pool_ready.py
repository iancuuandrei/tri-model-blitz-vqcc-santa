"""Export only the synthesized and polished local subproblem programs."""
from campaign import *
pools=puzzles('pool.csv')
seed=read('pg1.csv')
assert set(seed)==set(pools)
with open('pool_ready.txt','w') as f:
    for k,prog in seed.items():
        replay(pools[k],prog)
        print(k,len(prog),file=f)
        for x in prog:print(*x,file=f)
print('polished helper sets',len(seed),total(seed))
