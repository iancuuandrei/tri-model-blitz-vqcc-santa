# SPDX-License-Identifier: Apache-2.0
from joint import *
from global3slice_47_166 import int_kernel
def pick_order(base,cols,n,seed):
    rng=random.Random(seed)
    K=int_kernel(cols+base)
    deps=[sum(((row>>i)&1)<<j for j,row in enumerate(K)) for i in range(len(cols))]
    N=len(cols)//2
    best=(-999,)
    for it in range(16000):
        a=rng.sample(range(N),n)
        S={}
        for i in a:
            for v in deps[2*i:2*i+2]: insert(S,v)
        deficit=2*n-len(S)
        if deficit<2:continue
        left=sorted(set(range(N))-set(a))
        path=[deficit]
        for j in range(8):
            if len(S)==len(K):break
            def red(v):
                while v and (p:=v.bit_length()-1) in S:v^=S[p]
                return v
            score=-1
            for i in left:
                u,v=deps[2*i:2*i+2]
                z=2 if not red(u) and not red(v) else int(not red(u) or not red(v) or not red(u^v))
                if z>score:best_i,score=i,z
                if z==2:break
            i=best_i
            for v in deps[2*i:2*i+2]: insert(S,v)
            a.append(i);left.remove(i)
            path.append(2*len(a)-len(S))
        score=min(x-2*j for j,x in enumerate(path))
        if (score,deficit)>best[:2]:
            best=(score,deficit,a+left,path)
            if score>=2:break
    print('order',n,len(K),it,best[:2],best[-1],flush=True)
    return best[2] if len(best)>1 else list(range(N))
if __name__=='__main__':
    from extra169 import joined,bench
    from cache169 import compile_cache89_153 as comp
    w=joined()
    for k in [6,9,3,13]:
        if Path(f'bench/dense_B{k}.json').exists():continue
        x,y=pair(w,k)
        for n in [10,11]:
            out=comp(x,y,mode='planted',n_pref_lock=n,seed=169+k,dt_targets=[18,16],prefix_budget=35000000,debug=True)
            print(k,out[1],flush=True)
            if out[1]['expected_one_way']<=270:
                bench(f'order_B{k}',x,y,out)
                break
