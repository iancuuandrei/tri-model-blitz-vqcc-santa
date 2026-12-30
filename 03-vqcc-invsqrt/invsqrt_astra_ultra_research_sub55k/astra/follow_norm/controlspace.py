from make_pairs import readbanks
from factor import *
def bothnets():
    nets=readbanks()
    nets.extend([[(10-a,10-b,t)for a,b,t in n[::-1]] for n in nets])
    return nets
def hyperplanes():
    # Relations are zero on F, 1, plus P1 (recovered after unshift).
    return [h for h in range(2,1024,2) if all((h&x).bit_count()%2==0 for x in F+[1023])]
def frequency(net):
    # Return one witness mask per available relation.
    H=hyperplanes()
    basis=span(P[2:9]+[P[1]^P[9]])
    completions=[]
    for a,b,q,c in care(net):
        valid=[z for z in basis if z&c==q]
        completions.append(valid)
    for h in H:
        if all(any((v&h).bit_count()%2==0 for v in group)for group in completions):
            yield h
def cheap(net,h):
    basis=[v for v in span(P[2:9]+[P[1]^P[9]]) if not ((v&h).bit_count()&1)]
    return [(a,b,next(z for z in basis if z&c==q))for a,b,q,c in care(net)]
def main():
    H=hyperplanes();print(H)
    # Any don't care allows a compensation on another if their relation bits differ.
    R=(1<<9)|(1<<8)|2
    from functools import lru_cache
    @lru_cache(None)
    def good(q,c):
        assert c&1 and not q&1
        freedoms=((1<<10)-1)^c
        basis=list(span([1<<j for j in range(1,10) if freedoms>>j&1]))
        agreed=[v^q for v in basis if not (((q^v)&R).bit_count()&1)]
        return sum(1<<j for j,h in enumerate(H) if any((v&h).bit_count()%2==0 for v in agreed))
    q=collections.Counter()
    def mask(n):
        r=(1<<len(H))-1
        for a,b,t,c in care(n):r&=good(t,c)
        return r
    with open('lowctrl.txt','w') as f:
        for i,n in enumerate(bothnets()):
            y=mask(n)
            print(y,file=f)
            for j,h in enumerate(H):
                if y>>j&1:q[h]+=1
    print([(h,q[h],[i for i in range(2,10)if (P[i]&h).bit_count()%2])for h in H])
if __name__=='__main__':main()
