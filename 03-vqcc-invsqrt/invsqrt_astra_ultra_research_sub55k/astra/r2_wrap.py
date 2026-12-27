"""Scope check only. An unbounded folded quotient can match a finite table.
This is a mathematical countermodel to a claim allowing arbitrary phase wraps,
not an implementation of the proposed capped divider.
"""
from r2_pade import *
def main():
    obs=json.loads((RQ/'pade_obstruction.json').read_text())
    xs=sorted({x for w in obs['witnesses'] for x in w['xs']})
    ns=[4*x for x in xs]  # k=1
    F=25
    M=1<<(F+10)
    words=[(refpair(x)[0]+(1<<29))>>30 for x in xs]
    # Rational cardinal basis evaluated directly at -C. L clears all denominators.
    den=[math.prod(n-w for w in ns if w!=n) for n in ns]
    L=4*math.lcm(*den)
    C=L*M
    assert C>4*max(ns)*(1+(1<<F))
    product=math.prod(w+C for w in ns)
    num=0
    for i,n in enumerate(ns):
        div=4*den[i]
        assert C%div==0
        num+=(4*words[i]+1)*(C//div)*(-1)**(len(ns)-1)*(product//(n+C))
    # Add C J prod(n-X) evaluated at X=-C, preserving every required residue.
    if num<=0:num+=C*product*(1+(-num)//(C*product))
    assert num>0
    margins=[]
    for x,n,w in zip(xs,ns,words):
        val,rem=divmod(num,C+n)
        assert val%M==w and (val+(2*rem>=C+n))%M==w
        assert 0<4*rem<C+n
        y,t=refpair(x)
        margins.append(t-abs((w<<30)-y))
    assert min(margins)>0
    hashnum=lambda v:hashlib.sha256(v.to_bytes((v.bit_length()+7)//8,'little')).hexdigest()
    d=dict(test='Only distinct original cross-ratio sample points. Unbounded numerator and whole-turn changes allowed.',
        samples=len(xs),precision=F,exact_matches=len(xs),minimum_margin=min(margins),
        offset_bits=C.bit_length(),numerator_bits=num.bit_length(),
        offset_sha256=hashnum(C),numerator_sha256=hashnum(num))
    print(d)
    save('r2_wrap',d,['common.py','r2_pade.py','r2_wrap.py'])
if __name__=='__main__':main()
