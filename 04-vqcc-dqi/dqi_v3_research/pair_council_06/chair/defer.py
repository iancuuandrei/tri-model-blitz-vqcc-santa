# SPDX-License-Identifier: Apache-2.0
"""A complete late numerator conversion. Tree gives only sorted original positions plus N1.
Fuses Newton conversion in pairs, using R4 variable tiles and R2 Retain; no oracle or degree input.
"""
from pathlib import Path
import runpy,time
from fixtures import HOME,R5,load,save,sys,sha,C,np,psutil,pack,unpack,cohort
from collections import Counter
prims=runpy.run_path(str(HOME.parent/'pair_council_04'/'astra_division'/'check.py'))
Fused=prims['Fused']
def cost(o):return sum(o.get(g,0) for g in ('CCX','CCZ','CSWAP'))
class Deferred(Fused):
    def __init__(self,src,n):
        super().__init__(src,n,35)
        self.boundary=840;self.X=self.words[:35];self.A=self.words[35:]
    def rebase(self,split):
        # Local remainder T0+T1 X -> (T0+a T1,T1) in the Newton basis 1,(X+a).
        for i in (range(0,34,2) if split else range(32,-1,-2)):
            q=self.A[i:]
            a,b=self.X[i:i+2]
            p=self.product(a,0,b,0)
            self.add(a,b)
            if split:
                self.add(b,q[-1]);self.add(p,q[-2])
                self.divide(q,b,p,False)
            self.product(a,0,q[1],0,target=q[0])
            if not split:
                self.merge(q,b,p,4)
                self.add(b,q[-1]);self.add(p,q[-2])
            self.add(a,b)
            self.erase_p(p,a,b)
            self.A[i:]=q
        expected=sum((2+(3*(m//2)+2 if split else m+(m+3)//4))*42 for m in range(1,34,2))
        return expected
    def convert(self,split):
        # On a repeated zero, the target being divided or multiplied is exactly zero.
        # The totalized Retain circuit explicitly checks this for every such lane.
        for k in (range(1,35) if split else range(34,0,-1)):
            for j in (range(k) if split else range(k-1,-1,-1)):
                self.add(self.X[j],self.X[k])
                if not split:self.add(self.A[j],self.A[k])
                self.scale(self.X[k],[self.A[j]],divide=split)
                if split:self.add(self.A[j],self.A[k])
                self.add(self.X[j],self.X[k])
        return 595*117
    def run(self,split):
        bills={}
        for fn in ((self.rebase,self.convert) if split else (self.convert,self.rebase)):
            before=self.o.copy();want=fn(split);delta=self.o-before
            assert cost(delta)==want,(cost(delta),want)
            assert self.pending is None and len(self.free)==36
            bills[fn.__name__]=dict(ops=dict(delta),T=cost(delta))
        out,price=self.finish(self.X+self.A)
        price['segments']=bills
        return out,price

def parentN(x):
    lib=C.CDLL(str(HOME/'tmp'/'root_ref.dll'))
    I=C.c_int;P=C.c_void_p
    lib.start_root.argtypes=[I]+[P]*5
    parent=np.empty_like(x)
    for begin in range(0,len(x),8192):
        z=x[begin:begin+8192]
        tmp=np.empty((len(z),107),np.uint8);k=np.empty(len(z),np.uint8);v=np.empty((len(z),2),np.uint16)
        assert not lib.start_root(len(z),*(a.ctypes.data for a in [z,parent[begin:],tmp,k,v]))
    return parent[:,:35].copy()
def main():
    fast="--fast" in sys.argv
    data=cohort(fast)
    if fast:data=data[:150]
    N=parentN(data);n=len(data)
    if not fast:assert sha(N[:102440])==load(R5/'receipts'/'linked_H.json')['numerator_sha256']
    source=pack(data[:,:35])+pack(N)
    q,down=Deferred(source,n).run(True)
    assert q==pack(data)
    print("VERIFIED deferred split",n,down["Q"],down["T"],flush=True)
    t,up=Deferred(q,n).run(False)
    assert t==source
    print("VERIFIED deferred merge",n,up["Q"],up["T"],flush=True)
    if fast:return
    save('deferred.json',dict(scope="N1 and ordered labels only to original weights and inverse. No label splitting cost included.",
        weighted=102400,directed=len(data)-102400,sha_leaves=sha(data),sha_N=sha(N),forward=down,inverse=up,T_both=down['T']+up['T'],
        HMR_weighted=(down['ops']['HMR']+up['ops']['HMR'])*102400,errors=0,unpaid_HMR=0,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
