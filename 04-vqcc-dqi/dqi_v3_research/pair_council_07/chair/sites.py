# SPDX-License-Identifier: Apache-2.0
"""All 35 public sites of the first fold, using a single temporary triple of words.
This verifies an interface that a consumer may read and leave unchanged."""
from unit import *
class Site(Machine):
    def pair_at(self,u,a,monic,reverse):
        if not reverse:
            self.cxmul(a[1],a[0],u)
            self.add(a[0],a[1])
        for h in range(2):
            c=u^h
            if monic:
                for j in bits(power(c,35)):self.x(a[h][j])
            for i in range(2,35):self.cxmul(a[i],a[h],power(c,i))
        if reverse:
            self.add(a[0],a[1])
            self.cxmul(a[1],a[0],u)
    def run(self,reference):
        N0,N1=self.words[:2];D0,D1=self.words[35:37]
        cuts=[]
        for i in range(35):
            u=2*i
            self.pair_at(u,self.words[:35],False,False)
            self.pair_at(u,self.words[35:],True,False)
            f=self.product(D0,0,D1,0)
            a=self.product(N0,0,D1,0)
            b=self.product(N1,0,D0,0)
            self.add(b,a);self.cxmul(a,b,u)
            assert self.vals([f,a,b])==pack(reference[:,i,:])
            # No classical consumer is credited. This is a cut after exactly three field products.
            cuts.append((price(self.o),self.o['HMR']))
            self.cxmul(a,b,u);self.add(b,a)
            self.product(N1,0,D0,0,erase=b)
            self.product(N0,0,D1,0,erase=a)
            self.product(D0,0,D1,0,erase=f)
            self.pair_at(u,self.words[35:],True,True)
            self.pair_at(u,self.words[:35],False,True)
            self.mark(str(i))
        result,bill=self.finish(self.words)
        assert cuts==[(126*(i+1),36*i) for i in range(35)]
        assert self.paid==1260*self.shots and bill['Q']==876 and bill['T']==4410
        return result,dict(**bill,HMR_lanes_checked=self.paid)
def main():
    fast='--fast' in sys.argv
    x=inp(fast);n=len(x);f,_,_=parent(x);del _
    ref=np.empty((n,35,3),np.uint16)
    hits=np.zeros(3,np.int64);call(dll("sites").sites,x,ref,hits)
    assert sum(hits)==n*35
    ids=sha(f);src=pack(f)
    del x,f
    out,bill=Site(src,n).run(ref)
    assert out==src
    print("VERIFIED temporary fold outputs",n,bill['T'],bill['Q'],hits.tolist(),flush=True)
    if fast:return
    assert ids==load(HOME/'receipts'/'thin.json')['ports'][0]['input_sha']
    write("sites",dict(VERIFIED=dict(scope="35 successive four-input to three-output probes of the first fold, each cleared immediately. No storage or next-layer consumer included.",
       weighted=102400,directed=n-102400,sha_input=ids,sha_35_triples=sha(ref),operations=bill,outputs_per_probe=36,input_bits=840,
       zero_one_multiple_factors=hits.tolist(),errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=peak())))
if __name__=="__main__":main()
