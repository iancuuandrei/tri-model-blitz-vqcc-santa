# SPDX-License-Identifier: Apache-2.0
"""Independent field lifts, correction counts and admissible-grid accounting."""
from ranklab import *
from verify_lifts import table

def solve(rows,n):
    piv={}
    for l,r in rows:
        while l:
            k=l.bit_length()-1
            if k not in piv:piv[k]=l,r;break
            a,b=piv[k];l^=a;r^=b
        else: assert not r
    assert len(piv)==n
    vals=[]
    for i in range(n):
        l,r=piv[i]
        vals.append(r^linear(vals,l^(1<<i)))
    return vals

def fourteen(leaf):
    w=next(i for i in range(2,4096) if mul(12,i,i)^i^1==0)
    cols=[mul(12,power(12,2,j),x) for j in range(6) for x in (1,w)]
    co=inverse(cols)
    q=lambda x,y:mul(2,x,y)
    def val(x,p):
        c=[x>>(2*j)&3 for j in range(6)]
        if p==4:return c[5]
        return X(q(u,power(2,p,j))for j,u in enumerate(c))
    def reduce2(x,b,c):
        lo=hi=0
        for j in reversed(range(6)):lo,hi=q(hi,c)^((x>>(2*j))&3),lo^q(hi,b)
        return lo,hi,lo^hi
    pairs=[(b,c)for b in range(4)for c in range(1,4)if all(q(x,x)^q(b,x)^c for x in range(4))]
    maps=[[val(x,p) for x in co]for p in range(5)]
    maps.extend([[reduce2(z,b,c)[j]for z in co]for b,c in pairs[:3]for j in range(3)])
    assert len(maps)==14
    rec=solve([(sum(q(E[i],E[j])<<(2*k)for k,E in enumerate(maps)),mul(12,1<<i,1<<j))for i in range(12)for j in range(12)],28)
    return sum((tensor(leaf,E,E,rec[2*i:2*i+2])for i,E in enumerate(maps)),[])

def complete(n,terms,Q):
    verify_field(n,terms,False)
    for side in range(2):
        for i,j in combinations(basis(n),2):
            def calc(x):
                return cross(terms,x,0) if not side else cross(terms,0,x)
            assert calc(i^j)^calc(i)^calc(j)==X(w for u,v,w in Q[side] if (dot(u,i)&dot(v,j))^(dot(u,j)&dot(v,i)))
    return {'terms':len(terms),'separate_setup':[len(x) for x in Q],'self_image':selfdims(terms,n,n),'basis_pairs':n*n}
def gf4_self(ts):
    # At each place the two independent cross matrices have the same left
    # and right exterior forms. Diagonal corrections use only CNOTs.
    l=[];r=[]
    for i in range(0,len(ts),2):
        a,b,c,d,w=ts[i]
        l.append([a,c,w^ts[i+1][-1]])
        r.append([b,d,w^ts[i+1][-1]])
    return [l,r]
def main():
    loc=ROOT/'results'
    ws=json.loads((loc/'witnesses.json').read_text())
    fs=json.loads((loc/'rank.json').read_text())
    leaf=fs['2']['sat_terms']
    t12=fourteen(leaf)
    t24=lift(24,4,lift(4,2,leaf))
    t126=lift(12,6,ws['6'])
    # GF(64) depends on x^6+x+1. Select the corresponding GF(64) subfield root.
    results={}
    for key,n,ts in [('12over4',12,t12),('24over4',24,t24),('12over64',12,t126)]:
        results[key]=complete(n,ts,gf4_self(ts))
    # Lift the same mixed products used in the converter to all 11 places.
    sat=fs['4']['sat_terms']
    g=table()
    for n in (12,24):
        t=lift(n,4,sat);verify_field(n,t,False)
        results[f'{n}over16']=dict(terms=len(t),self_image=selfdims(t,n,n),separate_setup=[len(t)*4//5]*2,basis_pairs=n*n)
    stats=[]
    for k in range(1,16,2):
        d={'length':k,'scalar':126*k,'gf16':95*k+240}
        d['selected']=min(d['scalar'],d['gf16'])
        stats.append(d)
    assert sum(2*(z['scalar']-z['selected'])for z in stats)==1056
    results['fwalk']=stats
    results['synthesis']={'forward_evaluations':sum(r+2 for r in range(2,35)),'return_evaluations':sum(range(2,35)),'separate_closings':33}
    print(json.dumps(results,indent=2))
    (loc/'applications.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
