"""Test a direct three-bit recovery law and the cost of serial reconstruction."""
from columns import columns, KW
from rank import rank
from design import HERE, N, np, inputx, cubic, solve, json

def recover(D,d,trace=False):
    history=((1<<18)-1-D-(1-(D&1)))>>1
    w=(history>>11)-64
    ell=2*w+1
    slope=16*d+((3*ell+2)>>2)
    s6=(2*(history>>12)-63)<<12
    h=cubic(s6,d,5,2)
    tri=(w*(w+1))>>1
    # Sum of the eleven unsigned rounded shifts is 2*slope-(slope>>10).
    # All other contributions are even apart from the fixed quadratic 1.
    terms=[(slope-1-(slope>>11))&7,(-3*tri)&7,(-h)&7]
    for i in range(11):
        shift=(slope+(1<<(i-1)))>>i if i else slope
        b=(history>>(10-i))&1
        terms.append((-b*shift)&7)
    # Elementary symmetric polynomials e_1,e_2,e_4 on unit digits, e_1,e_2
    # on twos and e_1 on fours. Validate via population counts modulo 2.
    # This evaluates the identity. It assigns no hardware price to popcount.
    a,b,c=(sum((v>>j)&1 for v in terms) for j in range(3))
    a1,a2,a4=a&1,(a>>1)&1,(a>>2)&1
    b1,b2,c1=b&1,(b>>1)&1,c&1
    top=a1+2*(a2^b1)+4*(a4^(a2&b1)^b2^c1)
    result=(1^((slope>>10)&1))+2*top-16*(D&1)
    if trace=='operands':return [(v,3) for v in terms]
    if trace:return result,[(v,1) for v in [a1,a2,a4,b1,b2,c1,a2&b1]]
    return result

def bound():
    xs=np.arange(1,65537,dtype=np.int64)
    xs[512:]=np.random.default_rng(42).integers(513,N+1,len(xs)-512)
    k,n,q,d,g=inputx(xs)
    groups=next(a['groups'] for a in json.loads((HERE/'adaptive.json').read_text()) if a['limit']==6)
    D,R,C,m,_=columns(g,d,trace=True,width_group=groups)
    pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
    end=pre[:-1]+[(D,19)]
    allcols=pre+end+R+C+[(m,14)]
    r=rank(allcols)
    assert r==216
    # First regenerate the low word by replaying the slope tail. At the
    # entrance to the main inverse, 36 qubits plus constant span at most 37.
    replay=end+[(v,4) for v,_ in R[6:]]
    before=rank(replay)
    serial=before-rank(end) + r-37 + r-rank(pre)
    lower=2*r-rank(pre)-rank(end)
    _,features=recover(D,d,True)
    with_features=lower+rank(allcols+features)-r
    return dict(raw_rank=r,base_lower=lower,serial_cut_rank=before,
                serial_lower=serial,upper_capacity_at_cut=37,
                reverse_with_seven_features_lower=with_features,
                conditions='Same grouped signals in both directions. Serial also visits each low 4-bit residue before reversing the tail. Seven features are counted only on return.')

if __name__=='__main__':
    report=bound()
    print(report,flush=True)
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        _,_,_,d,g=inputx(x)
        D,t,rows=solve(g,d,record=True,**KW)
        assert not t.any() and np.array_equal(recover(D,d),rows[-1][1])
    report.update(inputs=N,final_residual_disagreements=0)
    (HERE/'recovery.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Exact last residue on all inputs.',flush=True)
