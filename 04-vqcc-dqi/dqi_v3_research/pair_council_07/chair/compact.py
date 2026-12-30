# SPDX-License-Identifier: Apache-2.0
"""A complete 840-bit boundary for *encoded* weighted moments. No ancillary tag at the cut."""
from radical import *
from tag_witness import pattern
from fixtures import unpack
@lru_cache(None)
def carry24(b):
    # J(z) = z^2+z+Tr-one_element*bit0(z). Trace of J(z) carries the tag.
    return binary([r^(1<<j)^((B>>(j-12)&1) if j>=12 else 0) for j,r in enumerate(square24(b))])

class Compact(Radical):
    def block(self,d,x,y,b,rev,head):
        if head and not rev:
            self.gram(x,y,True)
            self.linear(x+y,binary(square24(b)),True)
        if (head and rev) or (not head and not rev):
            self.linear(x+y,carry24(b),True)
        self.evaluate(d,b)
        c,e=d[:2]
        flag=self.alloc();self.zero_xor(c+e,flag)
        self.cx(flag,c[0])
        if not head and not rev:
            tag=self.alloc();self.tags.append(tag)
            self.switched(x+y+[tag],b,flag,False)
        self.quadratic(c,e,x,y,b,rev if head else not rev)
        if not head and rev:
            tag=self.tags.pop()
            self.switched(x+y+[tag],b,flag,True)
            self.release(tag)
        self.cx(flag,c[0]);self.zero_xor(c+e,flag);self.release(flag)
        self.evaluate(d,b)
        if (head and not rev) or (not head and rev):
            self.linear(x+y,carry24(b))
        if head and rev:
            self.linear(x+y,binary(square24(b)))
            self.gram(x,y)
    def run_stage(self,head,rev,flags=None):
        self.tags=[]
        if flags is not None:
            assert rev and not head
            self.tags=self.alloc(4)
            for i,v in zip(self.tags,flags,strict=True):self.v[i]=v
        w=self.words[:35];d=self.words[35:]
        if head and not rev:
            self.join_t(w,False)
            a,h=w[8:],w[:8]
        else:a,h=w[:27],w[27:]
        if not head and rev:self.correct(a,h,d,True)
        if head!=rev:self.linear(sum(h,[]),transpose_crt(),True)
        for j in (range(3,-1,-1) if rev else range(4)):
            x,y=h[2*j],h[2*j+1]
            if not head and rev:self.gram(x,y,True)
            self.block(d,x,y,ROOTS[j],rev,head)
            if not head and not rev:self.gram(x,y)
        if head==rev:self.linear(sum(h,[]),transpose_crt())
        self.mark("projection" if head else "expand")
        if head and rev:self.join_t(w:=h+a,True)
        else:w=a+h
        if not head and not rev:self.correct(a,h,d,False)
        tags=[self.v[i] for i in self.tags]
        result,bill=self.finish(w+d+([self.tags] if self.tags else []),held=len(self.tags))
        assert self.paid==bill['ops']['HMR']*self.shots
        return result[:70],tags,dict(**bill,HMR_lanes_checked=self.paid)

def oracle(points,orig,real):
    out=real.copy()
    sqr=np.array([sq(i) for i in range(4096)],dtype=np.uint16)
    rt=np.argsort(sqr).astype(np.uint16)
    rec=np.array([power(i,4094) for i in range(4096)],dtype=np.uint16)
    wt=np.array([weight(i) for i in range(4096)],dtype=np.uint16)
    for i in range(0,len(points),8192):
        sl=slice(i,i+8192)
        x=points[sl,:35];g=points[sl,35:];gm=vmul(g,wt[x])
        for j,b in enumerate(ROOTS):
            # xi = sum g M(x)/(x+tau) in the dual quadratic factor, M'(tau)=1.
            h=vmul(gm,rec[sqr[x]^x^b])
            l=np.bitwise_xor.reduce(vmul(h,x^1),axis=1)
            t=np.bitwise_xor.reduce(h,axis=1)
            u=rt[l^vmul(t,b)];v=rt[t]
            c=np.ones(len(x),dtype=np.uint16);e=np.zeros_like(c)
            for q in orig[sl,:34:-1].T:c,e=vmul(e,b)^q,c^e
            c[(c|e)==0]=1
            r=vmul(u,c)^vmul(vmul(v,e),b)
            s=vmul(v,c^e)^vmul(u,e)
            out[sl,27+2*j]=sqr[r]^r^vmul(sqr[s],b)
            out[sl,28+2*j]=sqr[s]^s^((r&1)*B)
    return out

def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    witnesses=np.array([r for d in range(1,16) for r in pattern(d)],dtype=np.uint16)
    x=np.vstack((x,special(),witnesses));n=len(x)
    w=dll('radical');s=np.empty_like(x);call(w.startS,x,s)
    orig=np.empty_like(x);out=np.empty_like(x);back=np.empty_like(x)
    call(w.rad7,s,np.asarray(ROOTS,dtype=np.uint16),orig,out,back,np.zeros(12,np.int64))
    assert np.array_equal(back,s)
    del s,back
    if not fast:assert sha(orig[:-480])==load(HOME/'receipts'/'radical.json')['chart_sha']
    wanted=oracle(x,orig,out)
    assert np.all(np.any(wanted[-480::2]!=wanted[-479::2],axis=1))
    assert np.array_equal(out[-480::2],out[-479::2])
    hw=sha(wanted);src=pack(orig);expected=pack(out);wanted=pack(wanted)
    del x,orig,out
    port,t,dn=Compact(src,n).run_stage(True,False)
    assert not t and port==wanted
    print('VERIFIED compact',n,dn,flush=True)
    full,t,mat=Compact(port,n).run_stage(False,False)
    assert len(t)==4 and full==expected
    tags=[sum((v>>i&1)<<j for j,v in enumerate(t)) for i in range(n-480,n)]
    assert len(set(zip(tags[::2],tags[1::2])))==240
    got,c,dem=Compact(full,n).run_stage(False,True,t)
    assert not c and got==port
    back,c,up=Compact(got,n).run_stage(True,True)
    assert not c and back==src
    print('VERIFIED expansion and inverse',mat['T'],dem['T'],up['T'],flush=True)
    if fast:return
    assert sha(np.asarray(tags,np.uint8))==load(HOME/'receipts'/'tag_witness.json')['sha_tags']
    write('compact',dict(VERIFIED=dict(scope="Encoded cut at 840 bits. The last eight words are four invertibly packed quadratic residues, not literal moments. Optional expansion to plain 35 weighted moments with four live tags.",
        weighted=102400,directed=n-102400,ordered_collisions_separated=240,cut_bits=840,after_expansion_bits=844,sha_cut=hw,
        forward=dn,inverse=up,expand=mat,contract=dem,T_both=dn['T']+up['T'],errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=peak()),
        PROJECTED=dict(build=False,chart_creation_T=None,full_T=None)))
if __name__=="__main__":main()
