from common import *
def design(mass,seq):
    pool=[(mass[i],0,i) for i in range(76)]
    nodes=[]
    for k in range(74,-1,-1):
        need=seq[74-k]
        l,r=sorted(v for v in pool if v[1]==need)[:2]
        pool.remove(l);pool.remove(r)
        u,v=sorted([l[2],r[2]])
        nodes.append((u,v))
        pool.append((l[0]+r[0],need^(1<<(k%6)),u))
    assert len(pool)==1
    return np.array(nodes[::-1],'<i8')
def certify(e,J=6):
    seen={0}
    assert e.shape==(75,2) and e.dtype==np.dtype('<i8')
    for p,c in e:
        assert p in seen and c not in seen and 0<=c<76
        seen.add(c)
    mask=[0]*76
    for k in range(74,-1,-1):
        a,b=e[k];assert mask[a]==mask[b],(k,mask[a],mask[b])
        mask[a]^=1<<(k%J)
    return mask[0]

