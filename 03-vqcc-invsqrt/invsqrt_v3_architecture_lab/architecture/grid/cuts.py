"""Falsifiable restrictions on explicit-row designs.
A GF(2) lower bound is over actual valid inputs. Every branch of a
basis-preserving gate program has the same limit on fresh products.
"""
from shell_gate import *
def width(a):
    return int(np.maximum(a,-1-a).max()).bit_length()+1
def table(x,drop=2,shifted=False):
    k,q,d,g=normalized(x)
    if shifted:
        from mid import midpoint
        h,r,rows=midpoint(g,d,True)
    else:h,r,rows=grid_direct(g,d,3,trace=True,drop=drop)
    base=[(np.ones_like(k),1),(q,7),(k,4),((k==9).astype(np.int64),1)]
    pre=base+[(g,15)]
    end=base+[(h,19-drop)]
    states=[pre]
    info=[]
    code=h+(1<<(18-drop))
    for ix,(a,p,t,v,df) in enumerate(rows):
        j=17-ix
        prefix=(code>>(j+1-drop),ix+1)
        res=(v,width(v))
        assert np.all(((prefix[0]&1)==1)==(a>0))
        assert np.array_equal(wrap(v,res[1]),v)
        mag=-a*df
        assert mag.min()>=0
        op=(mag,int(mag.max()).bit_length())
        states.append(base+[prefix,res])
        acc=states[-2]+[prefix]
        sq=d*d
        # One explicit product per new p, full or reduced precision.
        lin=(p>>j)*sq
        quad=(p>>j)**2*sq
        info.append(dict(state=[res],step=[op],abs=[(t,width(t))],
            square=[(sq,18)],linear=[(lin,width(lin))],quad=[(quad,width(quad))],
            live_operand=rank(acc+[op])-1,live_threshold=rank(acc+[(t,width(t))])-1,
            live_square=rank(acc+[(sq,18)])-1,live=rank(acc)-1))
    rb=rank(pre);re=rank(end)
    result={}
    for keys in ('state','state step','state abs','state step abs',
                 'state square linear','state square linear quad','state step abs linear quad'):
        mid=[col for row in info for key in keys.split() for col in row[key]]
        full=rank(pre+end+mid)
        cuts=[rank(states[i]+states[i+1]+[col for key in keys.split() for col in row[key]]) for i,row in enumerate(info)]
        # If both lanes start with clean extra space at the two interfaces,
        # the concatenated rank test applies. With garbage at every cut use
        # only the 37-dimensional per-interval limit on a 36-wire computer.
        rest=rank(states[1]+end+[col for row in info[1:] for key in keys.split() for col in row[key]])
        result[keys]=dict(span=full,clean_forward=full-rb,clean_reverse=full-re,
            after_first=2*rest-rank(states[1])-re,
            clean_roundtrip=2*full-rb-re,row_by_row_Q36=2*sum(max(0,z-37) for z in cuts),
            row_by_row_clean=sum(2*z-rank(states[i])-rank(states[i+1]) for i,z in enumerate(cuts)))
    return dict(sample=len(x),drop=drop,start=rb,final=re,bounds=result,
       live={key:[row[key] for row in info] for key in ('live','live_operand','live_threshold','live_square')})
if __name__=='__main__':
    x=np.arange(1,32769,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    for shifted in (False,True):
        data=table(x,shifted=shifted)
        save('cuts_mid.json' if shifted else 'cuts.json',data)
        print(shifted,{k:d['after_first'] for k,d in data['bounds'].items()},flush=True)
