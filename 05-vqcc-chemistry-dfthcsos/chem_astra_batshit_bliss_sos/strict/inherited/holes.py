# SPDX-License-Identifier: Apache-2.0
"""Solve the five-output final block using eleven joint high-row constraints.
Outside-contract padding is implicit. On-contract changes require zero amplitude."""
from lastblock import *
def gen(k,folder,count,seed,source='seed/plans'):
    root=Path(folder);root.mkdir(exist_ok=True)
    targets,cache,out,reach,pool,sl,V=prefix(k,source)
    d=dict(np.load(Path(source)/'factor.npz'))
    w=d['angle_words'];dead=deadmask(w,d['tree_edges'])
    assert len(sl)==5
    support=sum(65535<<(16*(i+1)) for i in bits(V))^(65535 if V.bit_count()&1 else 0)
    heldout=support&sum(7<<(16*i) for i in range(77))
    holes=[]
    for i in sl:
        a=ALL&~heldout
        for bit in bits(reach[i]):a&=pack(dead[:,k*5+bit//7])
        # A low cell in the C-4 parity support can move together with a
        # second cell of the same low index. Only the common parity is fixed.
        eligible=ALL
        for bit in bits(reach[i]):eligible&=pack(dead[:,k*5+bit//7])
        cols=[(t,) for t in bits(a)]
        for l in range(3):
            B=[t for t in bits(eligible&heldout) if t%16==l]
            cols.extend((B[0],t) for t in B[1:])
        holes.append(cols)
    print('holes',k,list(map(len,holes)),flush=True)
    X=[mixed(targets[out[i]])[:75] for i in sl]
    need=sum(((sum((((targets[out[i]]>>(16*h))^targets[out[i]])&1)<<(h-1) for h in range(1,77))&V).bit_count()%2)<<j for j,i in enumerate(sl))
    P=[rows_from(t)[:75] for t in pool]
    def mat(x):return sum(u<<(15*i) for i,u in enumerate(x))
    def unfold(m):return [(m>>(15*i))&32767 for i in range(75)]
    A=[mat(x) for x in P]
    rng=Random(seed+51*k)
    for it in range(count):
        zs=[rng.getrandbits(75) for j in range(11)]
        def syn(x):return sum(mul(z,x)<<(15*i) for i,z in enumerate(zs))
        M=[syn(x) for x in P];cacheS={}
        S=span(M);T=[];masks=[];val=need
        for j,hh in enumerate(holes):
            key=tuple(hh)
            if key not in cacheS:
                aux=[unfold(reduce(xor,(mat(rows_from(cell(a))[:75]) for a in aa))) for aa in hh]
                R=S.copy();ker=[]
                for l,x in enumerate(aux):
                    u=add(R,syn(x),1<<(len(P)+l))
                    if u is not None:ker.append(u)
                cacheS[key]=R,ker,A+[mat(x) for x in aux]
            R,ker,atoms=cacheS[key]
            m=solve(R,syn(X[j]))
            if m is None:break
            m^=mul(rng.getrandbits(len(ker)),ker)
            T.append(unfold(mat(X[j])^mul(m,atoms)))
            masks.append(m)
            for h in bits(m):
                if h<len(P): val^=((V&pool[h][2]&pool[h][3]).bit_count()%2)<<j
                else:
                    for a in hh[h-len(P)]:
                        bank,low=divmod(a,16)
                        if not low:val^=(((V>>(bank-1))&1) if bank else V.bit_count()%2)<<j
        if len(T)!=5:continue
        rows=[sum(x[l]<<(15*i) for i,x in enumerate(T)) for l in range(75)]
        rows.append(mul(V&HB,rows))
        null=perp(rows,75)
        assert len(null)>=11
        raw=expand(rows,null[:11],15,5,rng)
        if raw is None:continue
        cur,moves=switch([(y,z,h,g,s) for s,y,z,h,g in raw],null[:11],15,5,V,val,rng,500)
        if not cur:continue
        terms=pool.copy()
        for j,m in enumerate(masks):
            for h in bits(m):
                if h<len(pool):terms[h]=(*terms[h][:-1],terms[h][-1]^reach[sl[j]])
                else:
                    for a in holes[j][h-len(P)]:
                        for bit in bits(reach[sl[j]]):
                            assert dead[a,5*k+bit//7]
                            targets[bit]^=1<<a
                            w[a,5*k+bit//7]^=1<<(bit%7)
        F=[reach[i] for i in sl]
        for y,z,h,g,s in cur:terms.append((y,z,h,g,mul(s,F)))
        cost=cache.compile(targets,terms,root/f'angle_k_{k}.plan')
        rec=dict(loader=k,seed=seed,trial=it,prefix=len(pool),rank=len(span(rows)),switch=moves,ccx=cost)
        print(rec,flush=True)
        (root/f'row{k}.json').write_text(json.dumps(rec,indent=2)+'\n')
        np.savez(root/'factor.npz',**d)
        return
    print(k,'no result',flush=True)
if __name__=='__main__':gen(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:5]),*sys.argv[5:])
