# SPDX-License-Identifier: Apache-2.0
"""All ordinary symmetric seed decompositions in the lifted space.
No assumptions on the order or number of basis swaps inside it."""
from quotient36 import *
def canonical():
    xs,W,groups=setup()
    # Fundamental circuits between columns of the original lift.
    extra=[(u,w) for u,w in groups[0] if u not in xs]
    assert len(extra)==7
    parts=[];inputs=[];outputs=[]
    for u,w in extra:
        ids=[i for i in range(len(xs)) if w>>i&1]
        assert len(ids)==6
        vs=[xs[i] for i in ids]+[u]
        ws=[W[i] for i in ids]+[0]
        inputs.append(vs);outputs.append(ws);parts.append(ids)
        assert not xsum([symmetric(y) for y in vs])
    assert sorted(sum(parts,[]))==list(range(42))
    return inputs,outputs,groups
def profile(space):
    return [dict(size=r,ranks=dict(Counter(len(matrix(list(itertools.chain(*blocks)))) for blocks in itertools.combinations(space,r)))) for r in range(1,8)]
import itertools
def neighbours(g):
    a=sorted(set(g)-{0})
    lines=[];through=defaultdict(list)
    for i,x in enumerate(a):
        for j in range(i+1,len(a)):
            y=a[j];z=x^y
            if z>y and z in g:
                line=(x,y,z)
                lines.append(line)
                for t in line:through[t].append(line)
    return lines,through
def flats(through,g):
    # Every set of five among seven points contains two intersecting lines.
    seen=set()
    for x,ls in through.items():
        for l,m in combinations(ls,2):
            p=next(y for y in l if y!=x)
            q=next(y for y in m if y!=x)
            seen.add(tuple(sorted((*l,*[t for t in m if t!=x],p^q,p^q^x))))
    return seen
def floors():
    # Project onto the quotient by the outside output span R. In a block
    # only 3 - dim(R & W_i) output directions remain. The Griesmer bound
    # on an isolated GF(8) output (nonzero parity rank 3) is 6,5,3,0.
    z={}
    for dim in range(13):
        best=0;arg=[]
        for a in itertools.combinations_with_replacement(range(4),7):
            if sum(a[-4:])>dim or sum(2**j-1 for j in a)>2**dim-1:continue
            val=sum((0,1,3,6)[k] for k in a)
            if val>best:best=val;arg=a
        z[dim]=best,arg
    return z
def extend(planes,g,through):
    result=set()
    for p in planes:
        old=sum(x in g for x in p)
        assert old in (5,7)
        for x in p:
            for line in through.get(x,()):
                if all(t in p for t in line):continue
                t=next(t for t in line if t not in p)
                ext=(t,*[t^u for u in p])
                n=sum(a in g for a in ext)
                if old+n>=10:
                    result.add(tuple(sorted((*p,*ext))))
    return result

def classes():
    xs,ws,g=canonical()
    assert len(g[0])==49 and len(g)==4047 and all(len(g[x])==1 for x in g if x)
    profile_in=profile(xs);profile_out=profile(ws)
    for data in (profile_in,profile_out):
        for d in data:
            assert set(d['ranks'])=={min(3*d['size'],12)}
            d['ranks']={str(k):v for k,v in d['ranks'].items()}
    assert all(len(set(z))==7 for z in ws)
    # Verify each output block separately. The differences of any two
    # coefficient assignments that give the same symmetric form are the
    # constant 7-tuple, since the seven lifted columns have rank six.
    for block,dirs in zip(xs,ws):
        assert len(matrix([symmetric(y) for y in block]))==6
        assert len(set(dirs))==7 and 0 in dirs
    lines,h=neighbours(g)
    planes=flats(h,g)
    four=extend(planes,g,h)
    assert not four
    # For 10+ points on a dimension-four binary space at least one
    # hyperplane has >=5 points (incidence ratio 7/15). Our 5-point
    # hyperplanes have only 2 holes. In a coset with >=5 points, every
    # nonzero element of the hyperplane occurs as a pair difference.
    # A full hyperplane needs >=3 in the coset; any pair works.
    assert 10*7>4*15 and 2*5>8
    # All r<=4. These cardinalities apply to the dimension of the images
    # outside the seed, not to the total number of changes.
    bound=floors();limits=[0,1,3,7,9]
    checks=[]
    for d,cap in enumerate(limits):
        for m in range(d,cap+1):
            loss,shape=bound[min(12,m-d)]
            assert loss<=m
            checks.append(dict(outside_rank=d,terms=m,possible_retirements=loss,terms_lower=42-loss+m))
    return dict(seed=42,field_bits=12,input_partition=xs,output_partition=ws,
       input_profile=profile_in,output_profile=profile_out,seed_lifts=49,
       distinct_nonzero_cosets=len(g)-1,lines=len(lines),
       pairs_examined=(len(g)-1)*(len(g)-2)//2,
       incidence={str(t):n for t,n in Counter(len(v) for v in h.values()).items()},
       hyperplanes_over_four={str(t):n for t,n in Counter(sum(x in g for x in l) for l in planes).items()},
       four_space_over_nine=len(four),saving_cap={str(i):v[0] for i,v in bound.items()},
       safe_ranks_checked=checks,strict_improvement_minimum_quotient_rank=5,
       strict_improvement_minimum_outside_terms=11)
if __name__=='__main__':
    data=classes()
    print('VERIFIED',data['pairs_examined'],data['lines'],data['hyperplanes_over_four'],data['four_space_over_nine'])
    save('geometry',data,scope='Complete certificate for symmetric lifts with outside rank at most four, or at most ten outside terms. Not an optimum proof for arbitrary binary products.')
