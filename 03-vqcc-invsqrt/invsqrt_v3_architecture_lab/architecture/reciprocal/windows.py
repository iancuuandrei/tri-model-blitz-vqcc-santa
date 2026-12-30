"""Falsification screen for 35-wire streamed threshold differences.
The support is restricted to actual inputs. All arithmetic ranks are exact over GF(2).
A relaxed lower bound below the target does not certify realizability.
"""
from integer import *
from budget import zero_step
import itertools
def run():
    # An explicit scale code is retained here. The extra rare flag is NOT required.
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,6144)])
    n,q,k=inputs(x,5);c=(2*q+1)<<4
    a=np.zeros_like(n);r=n-c*c
    trace=json.loads((here/'check5.json').read_bytes())
    plan=json.loads((here/'price5.json').read_bytes())
    one=(1<<len(x))-1
    fixed=[one]+word(q,5)+word(k,4)
    output=[]
    for j in range(20):
        w=1<<(19-j)
        minus=(r<0).astype(np.int64)
        nex=a+(1-2*minus)*w
        old=r;r=n-threshold(c,nex)
        T=np.abs(old-r);a=nex
        lo,hi=trace['residual_ranges'][j]
        width=int(max(hi,-lo-1)).bit_length()+1
        mask=(1<<width)-1
        fixed.append(pack(minus))
        A=(old^((minus-1)&mask))&mask
        B=(r^((minus-1)&mask))&mask
        assert np.array_equal((A+T)&mask,B)
        bits=word(T,width)
        pre=word(A,width);post=word(B,width)
        def cut(i):
            z=fixed+post[:i]+pre[i:]
            if i and i<width:
                low=(1<<i)-1
                carry=((A&low)+(T&low))>>i
                assert np.array_equal(carry,(((B^mask)&low)+(T&low))>>i)
                z.append(pack(carry))
            return z
        states=[cut(i)for i in range(width+1)]
        rk=[rank(z)for z in states]
        dp=[(0,0,[])]+[(10**8,0,[])for i in range(width)]
        dp_pre=dp.copy()
        for b in range(1,width+1):
            for l in range(b):
                sky=bits[l:b]
                X=states[l];Y=states[b]
                sx=rank(X+sky);sy=rank(Y+sky)
                live=max(sx,sy)-1
                if live>35:continue
                both=rank(X+Y+sky)
                bound=2*both-rk[l]-rk[b]
                op_bound=sx+sy-rk[l]-rk[b]
                # Assuming the addend is formed from scratch in each direction
                # with no other nonlinear state surviving when the ripple starts,
                # a conventional ripple must also generate the intermediate carries.
                carries=[states[i][-1]for i in range(l+1,b+(b<width))]
                cr=rank(X+Y+sky+carries)
                separated=op_bound+2*cr-sx-sy
                # Add a pivot obstruction to both separate addend syntheses.
                for base in (X,Y):
                    extra=zero_step(base,sky)[1]
                    separated+=extra
                for tab,charge in ((dp,bound),(dp_pre,separated)):
                    if tab[l][0]+charge<tab[b][0]:
                        tab[b]=(tab[l][0]+charge,max(tab[l][1],live),tab[l][2]+[b])
        output.append(dict(j=j,width=width,simultaneous=max(rank(states[0]+bits),rank(states[-1]+bits))-1,
                           relaxed=dp[-1],streamed=dp_pre[-1]))
    lim=plan['budget_lt']
    results={}
    for kind in ('relaxed','streamed'):
        cost=sum(r[kind][0]for r in output)
        results[kind]=dict(products_at_least=cost,conditional_remaining=lim-cost,conditional_floor=35*(plan['remaining_before_threshold']+cost))
    out=dict(sample=len(x),max_union=max(r['simultaneous']for r in output),limits=results,rows=output)
    (here/'windows.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['max_union'],results)
if __name__=='__main__':run()

