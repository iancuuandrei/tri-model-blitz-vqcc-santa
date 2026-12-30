"""Certify three eliminated low directions via disjoint within-block four-sums."""
from pack import *
from collections import defaultdict
from itertools import combinations
def quads(items,deltas):
    dct=defaultdict(list);hits=[]
    for i,x in enumerate(items):
        for j in range(i):
            y=items[j];s=dct[deltas[x]^deltas[y]]
            for a,b in s:
                if a<y:hits.append((b,a,y,x))
            s.append((x,y))
    return hits
def assign(n,J,m=14,seed=7901):
    assert (n-76)%127==0
    prev,cur,G,d=fixture(n,J,m,16)
    delta=list(map(int,payload(prev)^payload(cur)));gen=random.Random(seed)
    block=lambda i:max(0,1+(i-76)//127)
    slots=[list(range(t,t+4)) for h in range(n//16) for t in (16*h+3,16*h+7,16*h+11)]
    groups=[list(range(76))]+[list(range(a,a+127)) for a in range(76,n,127)]
    need=[[] for g in groups]
    split=[]
    for slot in slots:
        if block(slot[0])==block(slot[-1]):need[block(slot[0])].append(slot)
        else:split.append(slot)
    # First allocate the cross-boundary checks, then solve each independent
    # within-rho set packing by shuffled greedy independent restarts.
    for outer in range(15):
        order=np.full(n,-1,'i4')
        free=[set(t) for t in groups]
        for slot in split:
            seen={}
            for attempt in range(50000):
                def pair(a,b):
                    l=gen.choice(groups[block(a)]);r=gen.choice(groups[block(b)])
                    if l==r or l not in free[block(a)] or r not in free[block(b)]:return
                    return (l,r)
                a=pair(*slot[:2]);b=pair(*slot[2:])
                if a is None or b is None:continue
                seen[delta[a[0]]^delta[a[1]]]=a
                key=delta[b[0]]^delta[b[1]]
                if key in seen and len(set(seen[key]+b))==4:
                    xs=seen[key]+b
                    order[slot]=xs
                    for x in xs:free[block(x)].remove(x)
                    break
            else:raise ValueError(slot)
        for bi,items in enumerate(free):
            hits=quads(sorted(items),delta)
            ok=False
            for _ in range(800):
                gen.shuffle(hits);left=items.copy();take=[]
                for t in hits:
                    if left.issuperset(t):
                        take.append(t);left.difference_update(t)
                        if len(take)==len(need[bi]):ok=True;break
                if ok:break
            if not ok:break
            for slot,x in zip(need[bi],take):order[slot]=x
            todo=[p for p in groups[bi] if order[p]<0]
            vals=sorted(left);gen.shuffle(vals);order[todo]=vals
        else:
            assert sorted(order)==list(range(n)) and all(block(i)==block(j) for i,j in enumerate(order))
            data=fixture(n,J,m,16,order=order)
            x=payload(data[0])^payload(data[1])
            assert np.array_equal(x,np.asarray(delta)[order])
            assert not np.bitwise_xor.reduce(x[np.asarray(slots)],axis=1).any()
            return data,order
    return None
def run():
    rows=[]
    for J in [5,6]:
        for n in [1219,1346,1473]:
            for m in [14,16]:
                res=assign(n,J,m)
                if res is None: print('miss',n,J,m,flush=True);continue
                data,order=res;f=f'circuits/quad_{n}_{J}_{m}'
                np.save(f+'_order.npy',order)
                o=compile_one(data,16,use_dead=False,path=f)
                o.update(peels=3,groupsize=4,L=12)
                assert o['writes']<=6*m
                rows.append(o);csvsave('results/quad.csv',rows)
                print(o,flush=True)
    check()
if __name__=='__main__':run()
