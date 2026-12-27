# SPDX-License-Identifier: Apache-2.0
"""Generate linear equality obligations. The reverse verifier never uses a hash."""
import csv,json,collections,bisect
import ir
from array import array
def rep(w):
    p={}
    for i,v in enumerate(w):
        a=1<<i
        while v:
            h=v.bit_length()
            if h not in p:p[h]=v,a;break
            x,y=p[h];v^=x;a^=y
    def solve(v):
        a=0
        while v:
            x,y=p[v.bit_length()];v^=x;a^=y
        return a
    return p,solve
def bits(v):
    while v:
        t=v&-v;yield t.bit_length()-1;v^=t
def main():
    a,b,ops,tt=ir.gs()
    m=collections.defaultdict(list)
    refs=collections.Counter()
    obligations=[];types=collections.Counter()
    ids=array('i',[-1])*len(a)
    links=[]
    # Equalities for every single matched pair including cross-stage claims.
    with open('gates.csv')as f:
        for i,r in enumerate(csv.DictReader(f)):
            j=int(r['prev_global'])
            if j<0:continue
            assert j<i and tt[i]==tt[j]==49 and int(r['guard'])==0
            flip=int(a[i]!=a[j])
            assert (a[i],b[i])==((b[j],a[j])if flip else(a[j],b[j]))
            if ids[j]==-1:ids[j]=len(links)
            ids[i]=ids[j];links.append((j,i))
            for s in (0,1):
                obligations.append((2*i+s,2*j+(s^flip)));types['duplicate_control']+=1
    # Compare bases of the physical operand spaces directly. Eliminated
    # border arguments are aliases of exactly the four individual inputs.
    with open('algebra.csv')as f,open('blocks.txt','w') as blocks:
        for r in csv.DictReader(f):
            i=int(r['start']);j=int(r['end']);n=24 if r['kind']=='L24' else 12
            if 'reconstructed' in r['map']:
                refs[r['A']]+=1;refs[r['B']]+=1;continue
            print(i,j,n,file=blocks)
            for s,src in enumerate((a,b)):
                v=src[i:j+1]
                vec=ir.reduce(v);assert len(vec)==n
                p,solve=rep(v)
                m[r['AB'[s]]].append((vec,[[2*(i+k)+s for k in bits(solve(x))]for x in vec]))
    for v in m.values():
        for vec,form in v[1:]:
            assert vec==v[0][0]
            for f,g in zip(v[0][1],form,strict=True):
                obligations.append((*f,*g));types['same_space_basis']+=1
    assert not(set(m)&set(refs))
    with open('claims.txt','w')as f:
        print(len(obligations),len(links),file=f)
        for i,j in enumerate(ids):
            if j>=0:print(i,j,file=f)
        print(-1,-1,file=f)
        for k,r in enumerate(obligations):
            for coord in r:print(coord,k,file=f)
    print(types,'physical shared classes',sum(len(v)>1 for v in m.values()),'holes',len(refs),'max',max(refs.values()))
if __name__=='__main__':main()
