"""An ordered GF(2) rank certificate. No assumed cost for a classical popcount."""
from network import *
from rank import rank
from collections import Counter

def independent_rank(cols):
    # Second implementation, eliminate rows on least significant pivots.
    a=np.stack([((v>>j)&1).astype(np.uint8) for v,width in cols for j in range(width)],axis=1)
    vectors=np.packbits(a,axis=1,bitorder='little')
    pivots={}
    for row in vectors:
        z=int.from_bytes(row,'little')
        while z:
            p=z&-z
            if p not in pivots:
                pivots[p]=z
                break
            z^=pivots[p]
    return len(pivots)

def certificate():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,R,C,M,_=columns(g,d,'binary',True,GROUPS)
    _,features=recover(D,d,True)
    pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
    end=pre[:-1]+[(D,19)]
    left=pre+R[:7]+C+[(M,14)]
    right=end+R[6:]+[(M,14)]
    # At the cut both R[6] and M must be obtainable by affine operations.
    # The entire prefix of the path includes the input k,q,g. The suffix
    # includes k,q,D. These need not all be live at the cut.
    sets=dict(start=pre,end=end,left=left,right=right,
              right_features=right+features,union=left+right,union_features=left+right+features)
    ranks={key:rank(cols) for key,cols in sets.items()}
    independently={key:independent_rank(cols) for key,cols in sets.items()}
    assert ranks==independently
    print(ranks,flush=True)
    def bounds(Q,explicit):
        capacity=Q+1
        L=ranks['left']
        R=ranks['right']
        Rinv=ranks['right_features'] if explicit else R
        forward=L-ranks['start']+max(0,R-capacity)
        reverse=Rinv-ranks['end']+max(0,L-capacity)
        old=ranks['union']-ranks['start']+ranks['union_features' if explicit else 'union']-ranks['end']
        floor=max(old,forward+reverse)
        return dict(width=Q,capacity=capacity,forward_cut=forward,reverse_cut=reverse,
             unordered=old,lower=floor,score_floor=Q*(987+chosen['sol']['charge']+floor))
    out=dict(sample=len(x),unique_x=int(len(np.unique(x))),seed=42,first=512,
         inputs_sha256=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest(),
         column_ranks=ranks,row_ranks=independently,groups=GROUPS,checkpoint='R[6] and M available at tail entrance in both directions',
         clean_endpoints=True,base=bounds(36,False),with_features=bounds(36,True),
         budget=58000/36-987-chosen['sol']['charge'])
    assert out['base']['lower']==392 and out['with_features']['lower']==396
    (ROOT/'cut.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['base'],out['with_features'],flush=True)
if __name__=='__main__':certificate()

