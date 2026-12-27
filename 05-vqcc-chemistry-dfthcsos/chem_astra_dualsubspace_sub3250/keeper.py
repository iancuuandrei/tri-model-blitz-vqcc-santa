# SPDX-License-Identifier: Apache-2.0
"""Let all four non-linear low coordinates share the live high subspace.
The final closure is tested on its intersection with the pure high algebra."""
from support38 import *
from ctypes import byref
from archive import dump
def proj(x):
    return sum(((solve(Lspan,x)>>i)&1)<<(153+i-46) for i in range(46,50))
def demands(terms):
    return [t for y,z,h,g,f in terms for t in (h|proj(y),g|proj(z))]
def test(folder,k):
    folder=Path(folder)
    path=next(folder.glob(f'narrow{k}_*.json'))
    raw=json.loads(path.read_text());terms,ev,meta=raw
    W=FREE+[a&b for a,b in ev]+[1<<(153+j)for j in range(4)]
    assert len(W)<=90
    goal=meta['goal'];rest=terms[goal:];checks=[int(s,16) for s in meta['checks']]
    rng=Random(513+73*k)
    lib=CDLL(str(Path('keeper.dll').resolve()))
    fn=lib.suffix;maps=(c_uint64*(3*245))()
    Z=perp([sum(((z&x).bit_count()%2)<<j for j,x in enumerate(quad)) for z in checks],len(quad))
    Q=[mul(m,quad)for m in Z]
    best=999
    for it in range(3):
        rng.shuffle(rest);H=demands(rest)
        for p in (5,4):
            stats={}
            for no in range(165 if p==4 else 3):
                B=span(FREE);A=[]
                while len(A)<p:
                    v=mul(rng.getrandbits(len(Q)),Q)
                    if add(B,v,1) is None:A.append(v)
                tower=c_int(0)
                c=fn(array(W),len(W),array(H+A),len(H)+p,array(A),p,maps,min(145,best-1)-len(ev),byref(tower))
                stats[(c,tower.value)]=stats.get((c,tower.value),0)+1
                if tower.value!=77 or c+len(ev)>=best:continue
                best=c+len(ev)
                record=dict(k=k,cost=best+4+len(terms),high=best,p=p,terms=terms[:goal]+rest,ev=ev,goal=goal,
                            trajectory=[vector(maps,j)for j in range(c)],anchors=A,attempt=[it,no])
                print('wide',k,best,record['cost'],p,it,no,flush=True)
                dump(folder/'keeper.json',record)
                if best<=141 or (p==4 and best<=142):return
            print('stats',it,p,stats,flush=True)
if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]))