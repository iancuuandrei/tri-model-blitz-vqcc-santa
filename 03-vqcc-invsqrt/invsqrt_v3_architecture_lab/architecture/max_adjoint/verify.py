"""Verify the stored parity separators directly, without matrix elimination."""
from predecessor import canonical
from transport import *
from game import bound

def verify():
    cols,xs=canonical()
    assert len(set(xs))==N and min(xs)>=1 and max(xs)<=3133452
    data=json.loads((HERE/'separators.json').read_text())
    assert data['xs']==xs
    pairs=0
    for t in range(13):
        for j in range(2,9):
            target=34+8*t+j-1
            mask=int(data['masks'][f'{t},{j}'],16)
            assert (cols[target]&mask).bit_count()%2==1
            other=[a for i,a in enumerate(cols) if i not in (target,target-1)]
            for a,b in itertools.combinations_with_replacement(other,2):
                assert (a&b&mask).bit_count()%2==0
                pairs+=1

    doc=json.loads((HERE/'witness.json').read_text())
    assert doc['xs']==xs
    ops=source()
    q0=pattern()[1]
    q,off,_=replay(ops,q0,0)
    q1,on,_=replay(ops,q0,1)
    assert q==q1
    result=json.loads((HERE/'result.json').read_text())
    assert result['cost']==json.loads(json.dumps(costs(ops)))
    assert len(result['tests'])==39
    # Directly check each certificate on raw preimages, both repair branches
    # for future rows. No echelon code involved. For u the current w must be 0.
    seen=set()
    for entry in result['tests']:
        i,t,b=entry['gate'],entry['row'],entry['bit']
        assert b not in seen and off[i]==on[i] and off[i][:2]==('HMR',b)
        seen.add(b)
        mask=int(doc['masks'][str(b)],16)
        assert (mask&off[i][2]).bit_count()%2==1
        threshold=i
        if b==GHOST[t]:
            threshold=next(k for k,(g,args,cond) in enumerate(ops[i:],i)
                           if g=='CCZ' and cond==b)
        raw=set(q)|{(1<<N)-1}
        raw.update(r[2] for k,r in off.items() if k>i)
        raw.update(r[2] for k,r in on.items() if k>threshold)
        for a,v in itertools.combinations_with_replacement(raw,2):
            assert (a&v&mask).bit_count()%2==0
    assert seen=={g+j for g in GHOST for j in range(3)}
    assert [bound(C) for C in (3,4)]==json.loads((HERE/'game.json').read_text())
    receipt=dict(status='PASS',key13=SHA,inputs=N,suffix_separators=len(seen),
                 pair_exclusions=91,allowed_pair_monomials=pairs,bounds_checked=2)
    print(receipt)
    (HERE/'verify.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__': verify()
