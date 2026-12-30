# SPDX-License-Identifier: Apache-2.0
"""Reversible in-place packing of the high position bits. Units are packed Boolean lanes."""
from collections import Counter
class Packer:
    def __init__(self,n,high):
        self.one=(1<<n)-1
        self.raw=[a[:] for a in high]
        self.marker=[]
        self.live=self.peak=840
        self.ops=Counter()
    def space(self,delta):
        self.live+=delta
        self.peak=max(self.peak,self.live)
    def product(self,a,b):
        self.space(1)
        self.ops["CCX"]+=1
        return a&b
    def release(self,x,a,b):
        assert x==(a&b)
        self.ops["HMR"]+=1
        self.ops["CZ_IF_HMR"]+=1
        self.space(-1)
    def insert(self,i):
        # XOR an indicator at H[i+h] using the truth table's ANF.
        # Delta_j(h) = XOR_{s superset j} product_{b in s} h_b.
        r=self.raw[i]
        def dfs(s,v,start):
            if s==0:
                self.marker[i]^=self.one
                self.ops["X"]+=1
            else:
                j=s
                while True:
                    self.marker[i+j]^=v
                    self.ops["CX"]+=1
                    if not j:break
                    j=(j-1)&s
            for b in range(start,5):
                w=self.product(v,r[b]) if s else r[b]
                dfs(s|(1<<b),w,b+1)
                if s:self.release(w,v,r[b])
        dfs(0,self.one,0)
    def toggle_high(self,i):
        # XOR the index of the last occupied lane of the 32-bit window.
        r=self.raw[i]
        def update(t,v):
            for b in range(5):
                if (t>>b)&1:
                    r[b]^=v
                    self.ops["CX"]+=1
        if not i:
            for j in range(32):update(j,self.marker[j])
            return
        # E_j = AND_{p>=j}(1+H[i+p]) for j=31..1, E_32=1.
        # h = XOR_{j=1..31} j * (E_j XOR E_{j+1}).
        # Here negative marker controls are explicitly conjugated by X.
        for j in range(1,32):self.marker[i+j]^=self.one
        self.ops["X"]+=31
        for b in range(5):r[b]^=self.one
        self.ops["X"]+=5
        v=self.marker[i+31]
        update(31^30,v)
        def block(start,stop,prev,do_update):
            z=[prev]
            for j in range(start,stop-1,-1):
                z.append(self.product(z[-1],self.marker[i+j]))
                if do_update:update(j^(j-1),z[-1])
            return z
        def free_stack(start,z):
            for a in range(len(z)-1,0,-1):
                self.release(z[a],z[a-1],self.marker[i+start-a+1])
        stack=[]
        start=30
        for length in (7,7,6,5,5):
            stop=start-length+1
            z=block(start,stop,v,True)
            if stop>1:
                stack.append((start,stop,v,z[-1]))
                v=z[-1]
                free_stack(start,z[:-1])
            else:free_stack(start,z)
            start=stop-1
        assert start==0
        for start,stop,v,end in reversed(stack):
            z=block(start,stop+1,v,False)
            self.release(end,z[-1],self.marker[i+stop])
            free_stack(start,z)
        for j in range(1,32):self.marker[i+j]^=self.one
        self.ops["X"]+=31
    def forward(self):
        for i in range(35):
            self.marker.extend([0]*(1 if i else 32))
            self.space(1 if i else 32)
            self.insert(i)
            self.toggle_high(i)
            assert not any(self.raw[i])
            self.raw[i]=None
            self.space(-5)
        assert self.live==731
    def reverse(self):
        for i in reversed(range(35)):
            self.raw[i]=[0]*5
            self.space(5)
            self.toggle_high(i)
            self.insert(i)
            release=1 if i else 32
            assert not any(self.marker[-release:])
            del self.marker[-release:]
            self.space(-release)
        assert self.live==840 and not self.marker

def check(n,high,markers):
    p=Packer(n,high)
    p.forward()
    assert p.marker==markers
    fwd=dict(p.ops)
    p.ops.clear()
    p.reverse()
    assert p.raw==high and fwd==dict(p.ops)
    assert p.peak==877 and fwd['CCX']==35*26+34*51
    return dict(peak_local_Q=p.peak,per_direction=fwd,roundtrip_T=2*fwd['CCX'])
