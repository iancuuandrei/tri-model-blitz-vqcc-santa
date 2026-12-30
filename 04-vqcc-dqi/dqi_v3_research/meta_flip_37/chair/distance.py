# SPDX-License-Identifier: Apache-2.0
"""A distance filter for arbitrary binary decompositions around the 7xGF8 seed."""
from pathlib import Path
import psutil,sys,json,collections,itertools
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent/'binary_divsteps_01'/'chair'))
import geometry36 as g
def run():
    us,ws,data=g.canonical()
    assert len(data)==4047 and len(data[0])==49 and all(len(v)==1 for k,v in data.items() if k)
    base=set(x for u in us for x in u)
    assert len(base)==49
    for u,w in zip(us,ws):
        assert len(set(u))==len(set(w))==7 and 0 in w
        assert len(g.matrix(u))==len(g.matrix(w))==3
        assert len(g.matrix([g.symmetric(x) for x in u]))==6
        # The isolated tensor of each block has seven nonzero output masks.
        flags={sum(((y&x).bit_count()%2)<<j for j,y in enumerate(w))for x in range(4096)}-{0}
        assert len(flags)==7
        for f in flags:
            rows=[g.xsum(a for j,a in enumerate(u) if (f>>j)&(a>>i)&1) for i in range(12)]
            assert len(g.matrix(rows))==3
    assert all(len(g.matrix(sum(s,[])))==12 for s in itertools.combinations(ws,4))
    floors={n:w[0] for n,w in g.floors().items()}
    assert list(floors.values())[:6]==[0,1,3,6,7,9]
    # At d=2 no more than 5 exterior products can remain in the exceptional case.
    for d in (1,2,3):
        print('d',d,'possible exterior counts up to 10',[m for m in range(d,11) if m<floors[m-d]],flush=True)
    lines,h=g.neighbours(data);flats=g.flats(h,data)
    ctr=collections.Counter(); examples=[]
    for f in flats:
        if all(z in data for z in f):
            inv=sorted(data[z][0][0]for z in f)
            dim=len(g.matrix(inv));ctr[dim]+=1
            if dim==3:examples.append(inv)
    # Verify the only way 6 inside products can be omitted with r<=3.
    opt=[s for s in itertools.combinations_with_replacement(range(4),7) if sum(s[-4:])<=3
         and sum((1<<v)-1 for v in s)<=7 and sum((0,1,3,6)[v]for v in s)>=6]
    print('full quotient planes by input rank',ctr,'rank three example',examples[:1],'omissions',opt,flush=True)
    assert len(lines)==2072 and sum(ctr.values())==296
    assert opt==[(0,0,0,0,0,0,3)]
    result=dict(basis_directions=len(base),nonzero_images=len(data)-1,lines=len(lines),
     quotient_planes_by_preimage_rank=ctr,exceptional_inputs=examples,
     block_slice_ranks=[3]*7,allowed_omissions=opt,floors=floors,
     preconditions='Verified against the #76 seven-block symmetric reference. No symmetry assumed of a candidate.')
    (root/'results/distance.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
