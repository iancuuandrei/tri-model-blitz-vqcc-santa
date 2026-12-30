from grouping import *
from netbank import code
def all_jobs():
    for n in (10,11):
        for c,h in family(n):
            head,l,r,t=probl(c,h)
            if len(l)>6:continue
            yield n,head,l,r,tuple(t[0]),tuple(t[1])
def enumerate_edges(n,g):
    edges=list(combinations(range(n),2))
    def go(E,perms,depth):
        if depth==g:
            yield E,perms;return
        for a,b in edges:
            for i,j in E[::-1]:
                if (a,b)==(i,j):break
                if a==i or a==j or b==i or b==j:
                    i=-1;break
                if (i,j)>(a,b):break
            else:i=-1
            if i>=0:continue
            yield from go(E+[(a,b)],perms+[tuple(b if k==a else a if k==b else k for k in p)for p in perms],depth+1)
    yield from go([],[tuple(range(n))],0)
def solve(n,g,tasks):
    f=list(permutations(range(n)))
    ti={v:i for i,v in enumerate(f)}
    index={t:sum(1<<j for j,v in enumerate(f) if all(b<0 or a==b for a,b in zip(v,t)))for task in tasks for t in task}
    targets={t:sorted(set(index[p] for p in t),key=int.bit_count)for t in tasks}
    out={}
    for E,perms in enumerate_edges(n,g):
        av=0
        for p in perms:av|=1<<ti[p]
        for t,conds in targets.items():
            if all(av&z for z in conds):out.setdefault(t,[]).append(E)
    return out
def main():
    jobs=list(all_jobs());print('jobs',len(jobs))
    small={}
    for n in (4,5):
        tasks=set(t for j in jobs for t in j[-2:]if len(t[0])==n)
        print(n,len(tasks),flush=True)
        for g in range(n-1,n+1):
            ans=solve(n,g,tasks)
            print(n,g,len(ans),sum(map(len,ans.values())),flush=True)
            small.update(ans)
            tasks-=set(ans)
    out={}
    with open('six_groups.txt','w') as f:
        for i,j in enumerate(jobs):
            n,e,l,r,t,u=j
            if u not in small:continue
            if len(l)==5 and t not in small:continue
            if len(l)==6:
                print(i,*[z for row in t for z in row],file=f)
            out[i]=dict(n=n,first=e,left=l,right=r,lu=t,ru=u,solutions=small[u],left_sol=small.get(t))
    print('retained',len(out),Counter((v['n'],len(v['right']),len(v['solutions'][0])) for v in out.values()))
    save('small_groups.json',dict(data=out))
if __name__=='__main__':main()
