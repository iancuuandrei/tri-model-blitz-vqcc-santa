# SPDX-License-Identifier: Apache-2.0
"""A joined S_lo,D -> N_weight,D transducer via the same finite constraints used in close.cpp."""
from unit import *
from triangular import adapter

class FusedWindow(Machine):
    def linear_split(self,a,back):
        # Head stays intact until all 27 projected moments are in place.
        if back:self.add(a[0],a[7])
        for i in (range(27) if back else range(26,-1,-1)):
            self.add(a[i+1],a[i+8]);self.cxmul(a[i],a[i+8],C0)
        if not back:self.add(a[0],a[7])
        self.mark("linear_split")
    def infinity(self,t,d,rev):
        # The leading 26 nonmonic coefficients of floor(D/M) are linear shears of d[9:35].
        for order in (range(34,8,-1),range(9,35)):
            for j in order:
                self.addterm(d,j,j+7,1);self.addterm(d,j,j+8,C0)
            if order.step<0:apply(self,t,d[34:8:-1],rev)
        self.mark("infinity")
    def run(self,rev):
        a=self.words[:35];d=self.words[35:]
        if not rev:
            self.linear_split(a,False)
            self.infinity(a[8:],d,False)
            v=a[:8][::-1]+a[8:][::-1]
            middle_state=self.vals(v+d)
            self.residues(v[:8],d,False)
            self.join(v,False)
        else:
            self.join(a,True)
            self.residues(a[:8],d,True)
            middle_state=self.vals(a+d)
            v=a[:8][::-1]+a[8:][::-1]
            self.infinity(v[8:],d,True)
            self.linear_split(v,True)
        out,bill=self.finish(v+d)
        assert self.paid==bill['ops']['HMR']*self.shots
        assert bill['Q']==872 and bill['T']==104*42+4*634
        return out,middle_state,dict(**bill,segments=self.sections,unpaid_HMR=0,HMR_lanes_checked=self.paid)

def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    n=len(x);f,g,stats=parent(x)
    w=dll("project_unit");s=np.empty_like(x);call(w.startS,x,s)
    del x
    if not fast:
        h=load(HOME/'receipts'/'close.json')
        assert sha(s)==h['moments_sha'] and sha(g)==h['pair_sha']
    # Independent middle packet by literal long division, not a simulator input.
    e=s[:,:8][:,::-1].copy();e[:,0]^=s[:,0]
    j=g[:,:35].copy()
    for i in range(34,7,-1):
        j[:,i-8]^=vmul(j[:,i],np.full(n,C0,np.uint16));j[:,i-7]^=j[:,i]
    p=np.hstack((e,j[:,8:],f[:,35:]))
    start=np.hstack((s[:,:35],f[:,35:]))
    hs,hp,hg=sha(start),sha(p),sha(g)
    src,goal=pack(start),pack(g)
    del s,e,j,start,g
    val,mid,down=FusedWindow(src,n).run(False)
    assert val==goal and mid==pack(p)
    del p
    print("VERIFIED direct adapter",n,down['Q'],down['T'],flush=True)
    orig,mid2,up=FusedWindow(val,n).run(True)
    assert orig==src and mid==mid2
    del orig,mid2,mid
    # Replay the two separate blocks on the identical input and compare actual physical outputs.
    sep,b1=adapter(src,n,False)
    assert sep==pack(f)
    del f
    out,b2=Machine(sep,n).run(False)
    assert out==goal
    del out
    undo,b3=Machine(goal,n).run(True)
    assert undo==sep
    back,b4=adapter(undo,n,True);assert back==src
    new=down['T']+up['T'];old=sum(b['T'] for b in (b1,b2,b3,b4))
    assert old==2*(6174+4678) and new==2*6904 and old-new==7896
    print("VERIFIED matched ports",n,old,new,old-new,flush=True)
    if fast:return
    write('fused',dict(VERIFIED=dict(scope="S[0:35],D to N_weight,D and inverse. Same inputs and outputs, no cost for obtaining D. Both paths replayed on the same lanes.",
        weighted=102400,directed=n-102400,sha_input=hs,sha_mid=hp,sha_output=hg,c=C0,
        forward=down,inverse=up,T_both=new,separate_T_both=old,separate_Q=max(b['Q'] for b in (b1,b2,b3,b4)),
        local_difference_T=old-new,separate_T_steps=[b['T'] for b in (b1,b2,b3,b4)],errors=0,restoration_errors=0,unpaid_HMR=0,
        peak_RSS_bytes=peak()),PROJECTED=dict(saving_vs_76=None,build=False)))
if __name__=="__main__":main()
