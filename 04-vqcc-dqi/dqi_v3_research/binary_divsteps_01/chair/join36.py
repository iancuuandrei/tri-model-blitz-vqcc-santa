# SPDX-License-Identifier: Apache-2.0
"""Join truth-table stages at identical live spans. Keep rotations of
a dependent last triplet, since the omitted direction may matter."""
from retire36 import *
def canonical(rows):
    a=matrix(rows)
    b=[]
    for j in sorted(a):
        u=a[j][0]
        for x in reversed(b):
            if (u>>(x.bit_length()-1))&1:u^=x
        b.append(u)
    return tuple(b)
@cache
def orbit(p):
    return tuple(tuple(expand(int(s,16),k) for s in p) for k in (0,21,42))
def key(p):
    return min(tuple(sorted((x,y,x^y))) for x,y in orbit(p))
@cache
def join(w):
    if not w:return tuple(X)
    return canonical(list(join(w[:-2]))+[a&b for a,b in orbit(w[-2:])])
def pool(quick=False):
    edges=read(ROOT/'receipts/edges.json')['VERIFIED']['edges']
    parents=defaultdict(dict)
    finals=defaultdict(dict)
    for i,(tag,n,*z) in enumerate(edges):
        w=tuple(z)
        dest=join(w)
        assert len(dest)==int(n)
        if tag=='2':
            if quick and (i%10) and n=='21':continue
            if int(n)==21:
                finals[join(w[:-2])][key(w[-2:])]=w[-2:]
            else:
                for a,b in orbit(w[-2:]):
                    # Undo the field power packing to retain rotations.
                    def pack(v):
                        return '%x'%sum(((v>>j)&1)<<i for i,j in enumerate(alpha))
                    k=tuple(sorted((a,b,a^b)))
                    finals[join(w[:-2])][k]=(pack(a),pack(b))
        else:
            assert tag in ('4','6')
            parents[dest][(join(w[:-2]),key(w[-2:]))]=w
    @cache
    def paths(d):
        if len(d)==12:return [()]
        out=[]
        for (src,_),w in parents[d].items():
            for old in paths(src):out.append(old+w[-2:] if old else w)
        return out
    for src,options in finals.items():
        for w in paths(src):
            for z in options.values():yield w+z
def sweep():
    profile=Counter();best={};pot=[];wider={};ok=Counter();tot=0
    for w in pool('--fast' in sys.argv):
        pairs,out,sig,_=shortened(w)
        (peak,order,s),state,n=graph(pairs,out)
        k=str((len(pairs),peak))
        profile[k]+=1
        best.setdefault(k,w)
        if peak<=13 or (len(pairs)==14 and peak<=14):
            pot.append(w)
            p,done,plan=schedule_candidate(w,peak,True)
            key=str((len(pairs),peak,done))
            ok[key]+=1;wider.setdefault(key,w)
        tot+=1
        if tot%1000==0:print('VERIFIED',tot,profile,flush=True)
    print('VERIFIED',tot,profile,len(pot),ok,flush=True)
    save('join',dict(tested=tot,live=profile,examples=best,shortlist=pot,
      greedy=ok,greedy_examples=wider),scope='Expression liveness after joining equal spans. Each full-rank triplet uses one GL(2) and rotation representative. In the rank-2 final orbit all three cyclic choices of omitted gate are retained. The second layer uses the original seed for each span. No global optimum claimed.')
if __name__=='__main__':sweep()
