# SPDX-License-Identifier: Apache-2.0
"""Unit projection on a new monic square-root chart. Four 1-bit tags retain
the exact kernels of the Artin-Schreier steps. No global locator is supplied."""
from shift_moments import Transposed,transpose_crt
from unit import *
from boolean import SQ
@lru_cache(None)
def square24(b):
    def column(i):
        if i<12:return sq(1<<i)
        y=sq(1<<(i-12))
        return mul(b,y)^(y<<12)
    return [sum(((column(i)>>j)&1)<<i for i in range(24)) for j in range(24)]
@lru_cache(None)
def change25(b):
    # L(t,h)=(t²+t+h*B*tau, t[0]); Tr_24/2(B*tau)=1. tau²=tau+b.
    rows=[r^(1<<j)^((B>>(j-12)&1)<<24 if j>=12 else 0) for j,r in enumerate(square24(b))]+[1]
    ops=binary(rows);inv=[1<<i for i in range(25)]
    for i,j in reversed(ops):inv[j]^=inv[i]
    return ops,rows,inv

class Radical(Transposed):
    def compact_scale(self,d,targets,divide):
        if len(self.free)>=30:return super().compact_scale(d,targets,divide)
        # One tighter scale at the fourth quadratic. w=norm(inv(d)), so it can also
        # be measured against h and recreated later. The source d is untouched.
        assert len(self.free)>=24
        n=self.form(N,d,6)
        t=self.form(T,n,3);z=self.form(Z,t,3);w=self.form(W,n+z,6)
        self.form(Z,t,3,z);self.form(T,n,3,t)
        h=self.form(H,d+w,12)
        self.form(N,d,6,n);self.form(N,h,6,w)
        nonzero=0
        for i in d:nonzero|=self.v[i]
        assert nonzero==self.one
        for a in targets:
            p,q=(h,d) if divide else (d,h)
            tmp=self.product(p,0,a,0)
            self.swap(a,tmp)
            self.product(q,0,a,0,erase=tmp)
        w=self.form(N,h,6)
        self.form(H,d+w,12,h)
        n=self.form(N,d,6)
        t=self.form(T,n,3);z=self.form(Z,t,3)
        self.form(W,n+z,6,w);self.form(Z,t,3,z);self.form(T,n,3,t);self.form(N,d,6,n)
    def switched(self,tags,b,flag,back):
        # If flag=1 the multiplier vanishes. Use identity instead of L in that case.
        _,forward,inv=change25(b)
        if back:forward,inv=inv,forward
        tmp=self.alloc(25)
        for i,r in enumerate(forward):
            for j in range(25):
                if r>>j&1:self.cx(tags[j],tmp[i])
        self.x(flag);self.swap(tags,tmp,flag);self.x(flag)
        for i,u in enumerate(tmp):
            self.measure(u)
            for j in range(25):
                if inv[i]>>j&1:self.pay(tags[j])
                if (inv[i]^forward[i])>>j&1:self.pay(flag,tags[j])
            self.finish_measure()
    def scalar_residue(self,d,x,y,b,tag,back):
        self.evaluate(d,b)
        c,e=d[:2]
        flag=self.alloc();self.zero_xor(c+e,flag)
        self.cx(flag,c[0]) # r <- 1 whenever r was zero
        self.quadratic(c,e,x,y,b,False)
        self.switched(x+y+[tag],b,flag,back)
        self.quadratic(c,e,x,y,b,True)
        self.cx(flag,c[0]);self.zero_xor(c+e,flag);self.release(flag)
        self.evaluate(d,b)
    def gram(self,x,y,inv=False):
        if inv:self.swap(x,y);self.add(y,x)
        else:self.add(y,x);self.swap(x,y)
    def residues_rad(self,hi,d,rev):
        self.linear(sum(hi,[]),transpose_crt(),True)
        for j in (range(3,-1,-1) if rev else range(4)):
            b=ROOTS[j];x,y=hi[2*j],hi[2*j+1]
            self.gram(x,y,True)
            if not rev:
                self.linear(x+y,binary(square24(b)),True)
                tag=self.alloc();self.tags.append(tag)
            else:tag=self.tags.pop()
            self.scalar_residue(d,x,y,b,tag,rev)
            if rev:
                self.release(tag)
                self.linear(x+y,binary(square24(b)))
            self.gram(x,y)
        self.linear(sum(hi,[]),transpose_crt())
    def mark(self,label):
        assert self.pending is None and len(self.free)+len(self.tags)==36 and not any(self.v[t] for t in self.free)
        o=self.o-self.last;self.last=self.o.copy()
        self.sections[label]=dict(T=price(o),HMR=o['HMR'],ops=dict(o))
    def correct(self,lo,hi,d,rev):
        # Q_i=quot(X^i U,M), M=X^8+X+c. The diagonal is monic.
        for order in (range(34,0,-1),range(1,35)):
            for j in order:self.addterm(d,j,j+7,1);self.addterm(d,j,j+8,C0)
            if order.step<0:
                if rev:apply(self,hi,d[34:27:-1],False)
                middle(self,lo,hi,d[1:][::-1])
                for i in range(4,8):
                    a=lo[2*i-8]
                    self.linear(a,SQ,True);self.add(a,hi[i]);self.linear(a,SQ,False)
                if not rev:apply(self,hi,d[34:27:-1],True)
        self.mark("monic_projection")
    def run(self,tag_values=None):
        rev=tag_values is not None
        self.tags=[]
        if rev:
            self.tags=self.alloc(4)
            for ix,v in zip(self.tags,tag_values,strict=True):self.v[ix]=v
        w=self.words[:35];d=self.words[35:]
        if not rev:
            self.join_t(w,False)
            a,b=w[8:],w[:8]
            self.residues_rad(b,d,False);self.mark("radicals")
            self.correct(a,b,d,False)
            w=a+b
        else:
            a,b=w[:27],w[27:]
            self.correct(a,b,d,True)
            self.residues_rad(b,d,True);self.mark("radicals")
            w=b+a;self.join_t(w,True)
        bits_out=[self.v[t] for t in self.tags]
        result,bill=self.finish(w+d+([self.tags] if self.tags else []),held=len(self.tags))
        assert self.paid==bill['ops']['HMR']*self.shots
        assert bill['Q']<=876 and bill['T']==sum(it['T'] for it in self.sections.values())
        return result[:70],bits_out,dict(**bill,segments=self.sections,unpaid_HMR=0,HMR_lanes_checked=self.paid)
def special():
    # A full set of 35 points realizes any monic U avoiding its support.
    # Force arbitrary subsets of the four irreducible factors to divide U.
    xs=list(range(1,36));rows=[]
    for mask in range(16):
        for salt in (0,1,2):
            vals=[]
            for x in xs:
                z=power(x,35-2*mask.bit_count())
                for j,b in enumerate(ROOTS):
                    if mask>>j&1:z=mul(z,sq(x)^x^b)
                if salt:
                    # Shift all points by a public field element, preserving the polynomial.
                    y=x^(salt<<9);z=power(y,35-2*mask.bit_count())
                    for j,b in enumerate(ROOTS):
                        if mask>>j&1:z=mul(z,sq(y)^y^b)
                assert z
                vals.append(power(sq(z),4094))
            rows.append([x^(salt<<9) for x in xs]+vals)
    return np.asarray(rows,np.uint16)
def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    x=np.vstack((x,special()));n=len(x)
    w=dll("radical");s=np.empty_like(x);call(w.startS,x,s)
    orig=np.empty_like(x);out=np.empty_like(x);back=np.empty_like(x)
    stats=np.zeros(12,np.int64);qs=np.asarray(ROOTS,dtype=np.uint16)
    call(w.rad7,s,qs,orig,out,back,stats)
    assert np.array_equal(back,s)
    # Force all combinations, including U mod M = 0.
    for j in range(16):
        for row in orig[n-48+3*j:n-45+3*j]:
            for i,b in enumerate(ROOTS):
                z=1;v=0
                for c in row[:34:-1]:z,v=mul(b,v)^int(c),z^v
                assert (not(z or v))==bool(j>>i&1)
    if not fast:assert sha(s[:-48])==load(HOME/'receipts'/'pencil.json')['sha_input']
    print("VERIFIED monic chart",n,stats.tolist(),flush=True)
    source=pack(orig);wanted=pack(out)
    ho,hp=sha(orig),sha(out)
    del back,x,s,out,orig
    y,t,down=Radical(source,n).run()
    assert y==wanted and len(t)==4
    print("VERIFIED projected monic",n,down["Q"],down["T"],down["ops"]["HMR"],flush=True)
    val,c,up=Radical(y,n).run(t)
    assert val==source and not c
    print("VERIFIED projected monic inverse",n,up["Q"],up["T"],up["ops"]["HMR"],flush=True)
    if fast:return
    write('radical',dict(VERIFIED=dict(scope="S to U,S_low chart and its inverse are CPU. Complete binary change from S_low,U to weighted S_low,U plus four kernel bits and back.",
       weighted=102400,directed=n-102400,chart_sha=ho,weighted_chart_sha=hp,zero_residue_counts=stats[:4].tolist(),
       zero_real_component_only=stats[4:8].tolist(),zero_tau_only=stats[8:].tolist(),extra_zero_patterns=16,flags_set=[v.bit_count() for v in t],
       input_bits=840,output_bits=844,forward=down,inverse=up,T_both=down['T']+up['T'],errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=peak()),
       PROJECTED=dict(build=False,chart_creation_T=None,full_T=None)))
if __name__=="__main__":main()
