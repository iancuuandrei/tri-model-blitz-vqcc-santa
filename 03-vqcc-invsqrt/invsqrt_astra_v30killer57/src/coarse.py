# SPDX-License-Identifier: Apache-2.0
"""Search a cheaper continued first division using single-bit rounding at a subset of positions."""
import core
from screen import *
from numeric import M,main
from exception import adjust_pre_div2,offset
from folded import correction
from router import observable
from angles import WITNESS,fit
lib.makecoarse.argtypes=[C.c_int]+[C.c_void_p]*6+[C.c_int]*3+[C.c_void_p]*4
class Trial(Chart):
 def __init__(self):
    self.n=N;self.mode=4;self.tag='cr';self.codes=(0,1,2)
    self.ids=np.zeros(self.n,np.int32);self.gaps=np.zeros(self.n,np.int64);self.w=np.empty(self.n,np.int64)
    self.p=np.empty(N,np.int32);self.u=np.empty(N,np.int32);self.dd=np.empty(N,np.int32)
    self.k=np.empty(N,np.int8);self.B=np.empty(N,np.int16);self.V=np.empty(N,np.int16)
    self.tar=np.empty(N,np.uint64);self.tol=np.empty(N,np.int64)
    self.D0=np.zeros(255,np.int32);self.q0=np.full(255,-1,np.int32)
    self.h=correction().astype(np.int32)
    f=TEMP/'prep.npz'
    if not f.exists():
     for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        ss=slice(i,i+len(x))
        k,n,q,dr=M.norm_root(x)
        if i==0:
            kk,qq,p,D,_=adjust_pre_div2(x[:255])
            self.D0[:4]=D[:4];self.q0[:4]=qq[:4]
            from norm_root import SMALL_N
            _,_,q[:3],dr[:3]=M.norm_root(np.array(SMALL_N,dtype=np.int64));k[:3]=8
        s,r=M.div1(q,dr,6)
        B=(q<<6)+sum((1-s[j])<<(6-j) for j in range(1,7))
        r+=(s[6]^s[4])*2+(s[6]^s[5])
        self.B[ss]=B;self.V[ss]=r;self.k[ss]=k
        self.tar[ss],self.tol[ss]=reference(x)
        if i==0:self.tar[:4]-=offset(x[:4]).astype(np.uint64)<<61
        if not i:self.set(0,n=len(x));self.check(i,len(x))
     np.savez(f,**{name:getattr(self,name) for name in ('k','B','V','tar','tol','D0','q0')})
    else:
     with np.load(f) as z:
        for name,val in z.items():setattr(self,name,val)
    assert self.set(0)==0
    self.check(1<<20,65536)
    self.baseD=self.dd.copy(); self.basew=self.w.copy(); self.basep=self.p.copy()
    self.baseu=self.u.copy()
 def check(self,i,n):
    x=np.arange(i+1,i+n+1,dtype=np.int64)
    k,q,p,D,_=adjust_pre_div2(x)
    u=2*p+correction()[(p>>7)+2048];y,r=main(q,u)
    for name,val,want in [('D',self.dd,D^(np.maximum(k-7,0))),('p',self.p,p),('u',self.u,u),('obs',self.w,observable(y,k))]:
        zz=val[i:i+n];idx=np.flatnonzero(zz!=want)
        if not i and name=='D':idx=idx[idx>3]
        assert not len(idx),(name,len(idx),np.c_[x,zz,want,self.V[i:i+n],self.B[i:i+n]][idx[:5]])
 def set(self,mask,alt=0,parity=0,n=N):
    self.wrap=lib.makecoarse(n,*arr(self.k,self.B,self.V,self.h,self.D0,self.q0),mask,alt,parity,*arr(self.w,self.p,self.dd,self.u))
    self.error=((self.w.astype(np.uint64)<<28)-self.tar).view(np.int64)
    return self.wrap
def candidates(t):
    seeds=np.array(WITNESS)-1
    modes=[0,1023]+[1023^(1<<i) for i in range(10)]+[1<<i for i in range(10)]+[1023>>i for i in range(1,9)]+[1023^(1023>>i) for i in range(1,9)]
    output=[]
    for mask in modes:
        a=t.set(mask)
        b=int((t.dd[:255]!=t.baseD[:255]).sum())
        r={'mask':mask,'mux_saved':mask.bit_count(),'invalid':a,'d_changes_small':b,'d_changes':int((t.dd!=t.baseD).sum())}
        if not a:
            for drop in (0,1):
                f,ix=t.lp(drop=drop,mask=0,seed=seeds,stop=(mask!=0),limit=60)
                r[str(33-drop)]=brief(f)
                if not f['rejected']:r['support'+str(33-drop)]=ix.tolist()
                if drop==0 and f['rejected']:break
        print({k:v for k,v in r.items() if not k.startswith('support')},flush=True)
        output.append(r)
        (ROOT.parent/'receipts'/'coarse.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':candidates(Trial())
