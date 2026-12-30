from common import *
import functools
def find(limit,root=3,mx=2):
    @functools.lru_cache(maxsize=60000)
    def dfs(s):
        k=len(s)-1
        if k==75:return [] if not any(s) else None
        if k>=limit and s[-1]>0 and any(v.bit_count()>1 for v in s):return
        if k>=limit and any((s.count(1<<l)-len(range(k+(l-k)%6,75,6)))%3 for l in range(6)):return
        j=1<<(k%6)
        for v in sorted(set(s),key=lambda v:(-int(bool(v&j)),-v.bit_count(),v)):
            w=v^j
            if k>=limit and j in s and v!=j:continue
            if w.bit_count()>(1 if k>=limit else mx):continue
            u=list(s);u.remove(v);u+=[w,w]
            ans=dfs(tuple(sorted(u)))
            if ans is not None:return [w]+ans
    z=dfs((root,))
    print(root,limit,dfs.cache_info(),rss(),flush=True)
    return z
if __name__=='__main__':
    for l in range(10,45,2):
        for r in [3,0,5,9,17,33]:
            z=find(l,r)
            if z:
                print(z[::-1]);save('bridge.json',z[::-1]);check();sys.exit()


