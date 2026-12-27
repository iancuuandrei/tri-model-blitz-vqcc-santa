# SPDX-License-Identifier: Apache-2.0
"""Recompute the dimensions of the selected six-word plane dictionaries."""
from stream import *
def main():
    z=dict(np.load('green.npz'));w,G=stages(z,7087)
    out=[]
    for k,d in enumerate(deltas(w)):
        L=planes(packed_table(d,k,G),k,717+139*k)
        columns=[sum(l<<(7*j)for j in bits(f)) for y,z,a,b,f in L for l in (y,z)]
        rank=len(span(columns))
        valid=(1<<len(w))-1
        g=0 if k==0 else 3 if k==12 else 6
        base=[valid]+[sum(((i>>j)&1)<<i for i in range(len(w)))for j in range(11)]
        if g:base+=[repeat(136)&valid]+[lift(v)&valid for v in G[1:g]]
        assert len(span(base))==len(base)
        low=[repeat(v)&valid for v in Low[3:]]
        query=[[(lift(u)^repeat(mul(l,Low)))&valid for u,l in [(a,y),(b,z)]]for y,z,a,b,s in L]
        def cum(groups,start):
            S=span(base+start);out=[len(S)-len(base)]
            for pair in groups:
                for v in pair:add(S,v,0)
                out.append(len(S)-len(base))
            return out
        first=cum(query,low)
        last=cum(query[::-1],[])[::-1]
        cap=128+1-39-(6-g)-len(base)
        assert cap==72
        floor,cut=max((len(L)+first[h]+max(0,last[h]-cap),h)for h in range(len(L)+1))
        out.append(dict(k=k,pairs=len(L),columns=rank,singletons=sum(not y or not z for y,z,*_ in L),
            prefix=first[cut],suffix=last[cut],cut=cut,capacity=cap,fixed_order_floor=floor))
    Path('cover_audit.json').write_text(json.dumps(out,indent=2))
    print([x['fixed_order_floor']for x in out],sum(x['fixed_order_floor']for x in out))
if __name__=='__main__':main()
