# SPDX-License-Identifier: Apache-2.0
"""Distance to closest input span, separate from the theorem with one fixed origin."""
from aggregate import *
def canonical(span):
    basis={}
    for v in span:
        while v:
            j=v.bit_length()-1
            if j not in basis:basis[j]=v;break
            v^=basis[j]
    for i in sorted(basis):
        for j in basis:
            if j>i and basis[j]>>i&1:basis[j]^=basis[i]
    return tuple(basis[i] for i in sorted(basis))
def reduction(v,base):
    for t in reversed(base):
        if (v>>(t.bit_length()-1))&1:v^=t
    return v
def analyze(ps,seeds):
    formulas={digest('mul12',a):a for a in ps}
    spaces=collections.defaultdict(list);counts=Counter()
    for a in formulas.values():
        v=[prod(x,y) for x,y,w in a]
        b=canonical(v)
        assert len(b)==42
        spaces[b].append(a)
    for b in spaces:
        dist=min(len(canonical([reduction(x,sg) for x in b]))for sg in seeds)
        counts[dist]+=1
    return dict(formulas=len(formulas),distinct_spaces=len(spaces),distance_to_bank=dict(sorted(counts.items())))
def main():
    key='38100'
    seeds=[canonical([prod(u,v)for u,v,w in a])for t,a in read(key) if t=='mul12'][:12]
    assert len(seeds)==12 and all(len(s)==42 for s in seeds)
    out={}
    for key in ('38100','38601'):
        ps=read(key)
        for pref in ('oldB','oldA','sameB','pickB'):
            if not (res/(pref+'_'+key+'.wins')).exists():continue
            sources=[pref+'_'+key]
            if pref in ('sameB','pickB'):sources+=['cert_'+pref+'_'+key]
            moves=[nex for src in sources for t,i,j,idx,prev,new,nex in witnesses(src,ps) if t=='mul12'and len(nex)==42]
            out[key+pref]=analyze(moves,seeds)
        del ps
    for mode in ('0','3'):
        a=[terms(line.split()[2:])for line in (res/'pilot'/('mul12_'+mode)/'accepted.dat').read_text().splitlines()if line.split()[1]=='42']
        out['pilot'+mode]=analyze(a,seeds)
    print(out)
    save(res/'distances.json',dict(VERIFIED=out,seed_spaces=len(set(seeds)),limit='Distances to the closest of the 12 seed spaces. No implication about #76 unless that reference is fixed.'))
if __name__=='__main__':main()
