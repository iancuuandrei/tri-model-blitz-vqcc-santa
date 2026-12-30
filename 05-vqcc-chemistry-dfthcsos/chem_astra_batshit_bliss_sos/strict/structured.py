# SPDX-License-Identifier: Apache-2.0
"""A restricted product solve over a complete five-bit bank subalgebra.
For fixed outer parts a,b, the missing (a+x)(b+y) class is linear in x,y
because xy is a five-bit function and the current cache contains them all.
"""
import sys
sys.path.insert(0,'inherited')
from retime import *
from itertools import combinations
def setup(small=(0,1,2,3,4)):
    lowpart=[FREE[j+1] for j in small]
    H=FREE.copy()
    initial=[]
    for deg in range(2,6):
        for ix in combinations(range(5),deg):
            left=lowpart[ix[-1]];right=ALLH
            for i in ix[:-1]:right&=lowpart[i]
            initial.append((left,right));H.append(left&right)
    assert len(span(H))==35
    L=[ALLH,*lowpart,*H[9:]]
    O=[x for x in FREE[1:] if x not in lowpart]
    return initial,H,L,O

def roll(H,L,O,Z,rng,limit=500,debug=False):
    # Work in the quotient by H + Z. Tag the Z coordinates separately to
    # require a genuinely new direction. Choose the same fixed component
    # for several tests when the outer dimension grows.
    T=span(H);S={j:(a,0) for j,(a,b) in T.items()}
    for j,x in enumerate(Z):add(S,x,1<<(64+j))
    if len(S)==len(T):return
    u=len(O)
    if u<6:
        seen=set();cands=[]
        for a,b in combinations(range(1,1<<u),2):
            key=tuple(sorted([a,b,a^b]))
            if key not in seen:
                cands.append((a,b));seen.add(key)
        rng.shuffle(cands);cands=cands[:limit]
    else:cands=((rng.randrange(1,1<<u),rng.randrange(1,1<<u)) for _ in range(limit))
    for it,(pa,pb) in enumerate(cands):
        if pa==pb:continue
        a=mul(pa,O);b=mul(pb,O)
        B=S.copy();ker=[]
        for i,v in enumerate(L):
            p=add(B,v&b,1<<i)
            if p is not None and p>>64:ker.append(p)
            p=add(B,v&a,1<<(i+32))
            if p is not None and p>>64:ker.append(p)
        w=solve(B,a&b)
        if w is None or not (w>>64 or ker):continue
        if ker:
            x=w^mul(rng.getrandbits(len(ker)),ker);w=x if x>>64 else w or ker[0]
            if not w>>64:w^=ker[0]
        x=a^mul(w&0xffffffff,L);y=b^mul((w>>32)&0xffffffff,L)
        assert solve(T,x&y) is None and solve(S,x&y) is not None
        return x,y,it+1
def getterms(k):
    terms=extract(f'inherited/plans/angle_k_{k}.plan')[0]
    return [t for t in terms if t[2] not in FREE+[0] or t[3] not in FREE+[0]]
def search(k,goal,trials,seed=4411,limit=100,twist=False):
    terms=getterms(k)
    initial,H,L,O=setup()
    start=time.time()
    best=0;watch={}
    for i in range(trials):
        rng=Random(seed+119713*k+523*i)
        tt=terms.copy();rng.shuffle(tt)
        Z=[v for t in tt[:goal] for v in t[2:4]]
        h=H.copy();o=O.copy();ev=initial.copy();tries=[]
        while len(h)<35+2*goal:
            r=roll(h,L,o,Z,rng,limit)
            if r is None:break
            x,y,n=r;ev.append((x,y));h.append(x&y);o.append(x&y);tries.append(n)
            if len(tries)>best:
                best=len(tries)
                print(k,goal,i,'hit',best,'try',n,round(time.time()-start,1),flush=True)
        watch[len(tries)]=watch.get(len(tries),0)+1
        if len(tries)==goal*2:
            print('success',i,k,goal,watch,flush=True)
            return tt,ev,tries
    print(k,goal,'hist',watch,'seconds',time.time()-start,flush=True)
if __name__=='__main__':
    args=list(map(int,sys.argv[1:]))
    r=search(*args)
    if r:Path(f'prefix{args[0]}_{args[1]}.json').write_text(json.dumps(r)+'\n')
