"""Stronger test with all other carry columns, even from previous rows."""
from transport import *

def canonical():
    xs,q0=pattern()
    carries={}
    ops=source()
    end,records,shots=replay(ops,q0,0,carries)
    assert len(carries)==104
    for op,b,x in records.values():
        if b in range(388,511) and b%10 in (8,9,0):
            t=next(t for t,u in enumerate(GHOST) if 0<=b-u<=2)
            assert carries[t,(2,6,4)[b-GHOST[t]]]==x
    base=[(1<<N)-1]+[x for x in end if x]
    assert len(base)==34
    cols=base+[carries[t,j] for t in range(13) for j in range(1,9)]
    return cols, xs

def kernel(values):
    m=len(values)
    rows=[(v<<m)|(1<<j) for j,v in enumerate(values)]
    pivots=[]
    step=8
    for k in range(N-step,-1,-step):
        table={0:0}
        keep=[]
        shift=k+m
        for r in rows:
            b=r>>shift
            z=table.get(b)
            if z is None:
                # Choose a new independent leading bit in the current byte.
                a=min(b^x for x in table)
                r ^= table[a^b]
                pivots.append(r)
                table.update({a^x:r^y for x,y in table.items()})
            else: keep.append(r^z)
        rows=keep
    assert all(r.bit_length()<=m for r in rows)
    pivots.sort(key=int.bit_length)
    assert len({r.bit_length() for r in pivots})==len(pivots)
    return rows,pivots

def dual(relations,pivots,m,forbidden,supervised):
    # Find evaluations on each monomial which annihilate every relation.
    constraints=Space()
    for r in relations: constraints.put(r&forbidden)
    y=constraints.separator(supervised)
    if not y: return 0
    assert y&forbidden==y and (y&supervised).bit_count()%2==1
    v=y
    for r in pivots:
        v|=((r&v).bit_count()%2)<<(r.bit_length()-1)
    return v>>m

def main():
    cols,xs=canonical()
    pairs=list(itertools.combinations_with_replacement(range(len(cols)),2))
    values=[cols[i]&cols[j] for i,j in pairs]
    relations,pivots=kernel(values)
    print('rank',len(pivots),'kernel',len(relations),flush=True)
    allowed=[]
    masks={}
    for t in range(13):
        for j in range(2,9):
            target=34+8*t+j-1
            ban={target,target-1}
            forb=sum(1<<i for i,pair in enumerate(pairs) if ban.intersection(pair))
            y=1<<pairs.index((0,target))
            mask=dual(relations,pivots,len(values),forb,y)
            if mask:
                assert (mask&cols[target]).bit_count()%2==1
                assert all((mask&v).bit_count()%2==0 for p,v in zip(pairs,values)
                           if not ban.intersection(p))
                masks[f'{t},{j}']=hex(mask)
            else: allowed.append((t,j))
    result=dict(source=SHA,signals=len(cols),products=len(values),rank=len(pivots),
                relations=len(relations),rejected=len(masks),subset_hits=allowed)
    print(result,flush=True)
    (HERE/'predecessor.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'separators.json').write_text(json.dumps(dict(xs=xs,masks=masks),separators=(',',':'))+'\n')
if __name__=='__main__': main()
