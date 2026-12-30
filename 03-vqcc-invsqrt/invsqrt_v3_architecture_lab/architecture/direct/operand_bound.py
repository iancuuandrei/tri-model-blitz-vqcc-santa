"""Additional rank required if a synthesizer exposes every 3-bit operand."""
from recovery import *
def exposure():
    xs=np.arange(1,65537,dtype=np.int64)
    xs[512:]=np.random.default_rng(42).integers(513,N+1,len(xs)-512)
    k,n,q,d,g=inputx(xs)
    groups=next(a['groups'] for a in json.loads((HERE/'adaptive.json').read_text()) if a['limit']==6)
    D,R,C,m,_=columns(g,d,trace=True,width_group=groups)
    pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
    end=pre[:-1]+[(D,19)]
    allcols=pre+end+R+C+[(m,14)]
    raw=rank(allcols)
    _,features=recover(D,d,True)
    operands=recover(D,d,'operands')
    direct=rank(allcols+features)
    full=rank(allcols+features+operands)
    fw=raw-rank(pre)
    return dict(raw_rank=raw,feature_rank=direct,expanded_rank=full,
                operand_count=len(operands),forward_lower=fw,
                with_features=fw+direct-rank(end),with_explicit_operands=fw+full-rank(end),
                scope='Same checkpoint assumptions as recovery.json. The extra columns occur on the return path only.')
if __name__=='__main__':
    report=exposure()
    print(report)
    (HERE/'operand_bound.json').write_text(json.dumps(report,indent=2)+'\n')
