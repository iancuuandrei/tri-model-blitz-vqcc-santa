# SPDX-License-Identifier: Apache-2.0
"""Normalize tight scalar pencils by the commuting GL(2,16) action."""
from actions40 import *
from functools import reduce,cache
from operator import xor
from itertools import permutations,combinations
def span(a):
    s=[0]
    for v in a:s+=[u^v for u in s]
    return s
def basis(a):
    q=[]
    for v in a:
        if v not in span(q):q.append(v)
    return q
T=[[mul(a,b,4)for b in range(16)]for a in range(16)]
I=[inv(x,4)for x in range(16)]
def sc(a,x):return T[a][x&15]^(T[a][x>>4]<<4)
def det(x,y):return T[x>>4][y&15]^T[x&15][y>>4]
def submap(x,y,q):
    b=I[det(x,y)]
    return tuple(sorted(T[b][det(z,y)]^(T[b][det(x,z)]<<4)for z in q))
@cache
def spaces():
    allS={tuple(sorted(span([1,16,x,y])))for x,y in combinations([u for u in range(1,256)if not u&17],2)}
    assert len(allS)==651
    reps=[]
    while allS:
        s=min(allS)
        orbit={submap(x,y,s)for x in s for y in s if det(x,y)}
        assert orbit<=allS
        allS-=orbit;reps.append((basis(s),len(orbit)))
    return reps
def matrix(tab):
    return sum(int(z)<<(8*i) for i,z in enumerate(tab))
def scalar(s):
    return matrix([sc(s,1<<i)for i in range(8)])
def cols(m):return [(m>>(i*8))&255 for i in range(8)]
def act(m,x):return reduce(xor,(v for j,v in enumerate(cols(m)) if x>>j&1),0)
def project(m,a):
    # All rank p splits of m=LR, encoded as L*E*R for E a rank p projector.
    u=basis(cols(m));assert len(u)==4
    r=[span(u).index(v)for v in cols(m)]
    return [matrix([span(u)[ev[x]]for x in r])for ev in idems()[a]]
@cache
def idems():
    d=[[]for _ in range(5)]
    for v in range(1<<16):
        co=[v>>(4*i)&15 for i in range(4)]
        ev=span(co)
        if all(ev[x]==x for x in co):d[rank(co)].append(ev)
    assert list(map(len,d))==[1,120,560,120,1]
    return d
def frames(t):
    delta=I[t]^1
    for j,(u,num)in enumerate(spaces()):
        ker=[sc(delta,v)for v in u]
        if rank(u+ker)<8:continue
        X=span(u+ker);Y=span(u+[0]*4)
        C=matrix([Y[X.index(1<<i)]for i in range(8)])
        assert all(rank(cols(m))==4 for m in (C,scalar(1)^C,scalar(t)^C))
        yield j,(scalar(1)^C,scalar(t)^C,C)
def demands():
    jobs={}
    for i,rec in enumerate(orbits):
        w,z,_,_=rec
        best=None
        for line in pl:
            if sum(z.count(j)for j in line)!=5:continue
            for x,y in permutations(ortho(line),2):
                t=norm(y,x)
                for v0 in range(1,16):
                    if v0 in (x,y,x^y):continue
                    for v1 in range(v0+1,16):
                        if v1 in (x,y,x^y)or v0^v1 in (x,y,x^y):continue
                        dirs=[x,y,v0,v1]
                        cnt=[[0]*4 for _ in range(4)]
                        for c in z:
                            u,s=divmod(sum(((c&a).bit_count()%2)<<j for j,a in enumerate(dirs)),4)
                            cnt[s][u]+=1
                        if cnt[0]!=[0,2,2,1]:continue
                        key=t,norm(v0,x),norm(v1,x),tuple(tuple(v) for v in cnt[1:])
                        if best is None or key<best:best=key
        assert best
        jobs[best]=i
    return jobs
def main():
    directory=Path('../tmp')
    jobs=demands()
    print('orbits of planes',len(spaces()),spaces(),flush=True)
    print('normalized',len(jobs),Counter(j[0]for j in jobs),flush=True)
    spec=[]
    for (t,s,w,cnt),j in jobs.items():
        for i,v in frames(t):
            counts=[[p[1]+p[3] for p in cnt],[p[2]+p[3]for p in cnt]]
            spec.append([j,i,t,s,w,scalar(s),scalar(w),*v,*[z for row in counts for z in row],*[p[3]for p in cnt]])
    print('total',len(spec),'frames per t',{t:len(list(frames(t)))for t in range(2,16)})
    Path('../results/pencil_specs.json').write_text(json.dumps({j:[t,s,w,c]for (t,s,w,c),j in jobs.items()},indent=2)+'\n')
    (directory/'pencils.dat').write_text('\n'.join(' '.join(map(str,l))for l in spec)+'\n')
if __name__=='__main__':main()
