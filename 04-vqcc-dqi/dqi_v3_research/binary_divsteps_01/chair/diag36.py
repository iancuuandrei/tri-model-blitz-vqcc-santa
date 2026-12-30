# SPDX-License-Identifier: Apache-2.0
from join36 import *
def narrow():
    for w in read(ROOT/'receipts/join.json')['VERIFIED']['shortlist']:
        pairs,out,sig,_=shortened(w)
        (peak,order,s),state,n=graph(pairs,out)
        if peak==12:yield w
def main():
    for w in narrow():
        pairs,out,sig,_=shortened(w)
        (peak,seq,s),state,n=graph(pairs,out)
        print('VERIFIED gates',pairs,out)
        print('VERIFIED optimum',peak,seq,s,n)
        I=0
        for pos,i in enumerate(seq):
            a,b=[ls(sig,x) for x in pairs[i]]
            g=a&b
            cur=[ls(sig,z) for z in state(I)]
            I|=1<<i
            need=[ls(sig,z) for z in state(I)]
            avail=X+[sig[j+6] for j in range(len(pairs)) if I>>j&1]
            T=extend(need,[a,b])
            f,_=paychain(need,cur+[g]);h,_=paychain(need,avail)
            print(pos,'in',len(cur),'need',len(need),'req',len(T),'pay',len(f),'or',len(h),'of',len(avail),'extra',len(extend(h,T))-len(h))
if __name__=='__main__':main()
