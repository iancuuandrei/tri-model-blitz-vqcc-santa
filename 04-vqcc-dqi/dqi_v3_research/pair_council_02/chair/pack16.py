# SPDX-License-Identifier: Apache-2.0
"""Interleaved 16-bin Elias–Fano packing, using one full 14-product chain per slot."""
from phase16 import neon

class Online16(neon['PackerG16']):
    def __init__(self,n):
        super().__init__(n,[])
    def index_xor(self,i):
        w=self.raw[i]
        def add(d,v):
            for j in range(4):
                if d>>j&1:
                    w[j]^=v
                    self.ops["CX"]+=1
        if not i:
            for j in range(16):add(j,self.marker[j])
            return
        # The rightmost marker in the window encodes the new high nibble.
        # E_j=AND_{t>=j}(1+H[i+t]) and E16=1. Index = sum j*(E_j+E_{j+1}).
        for j in range(1,16):self.marker[i+j]^=self.one
        self.ops["X"]+=15
        for bit in range(4):w[bit]^=self.one
        self.ops["X"]+=4
        e=[None]*16
        e[15]=self.marker[i+15]
        add(15^14,e[15])
        for j in range(14,0,-1):
            e[j]=self.product(e[j+1],self.marker[i+j])
            add(j^(j-1),e[j])
        for j in range(1,15):self.release(e[j],e[j+1],self.marker[i+j])
        for j in range(1,16):self.marker[i+j]^=self.one
        self.ops["X"]+=15
    def push(self,word):
        i=len(self.raw)
        assert len(word)==12
        self.raw.append(word[8:]);del word[8:]
        n=1 if i else 16
        self.marker.extend([0]*n)
        self.space(n)
        self.insert(i)
        self.index_xor(i)
        assert not any(self.raw[i])
        self.raw[i]=None
        self.space(-4)
        assert self.live==855-3*(i+1)
    def pop(self,word):
        i=len(self.raw)-1
        assert len(word)==8
        self.raw[i]=[0]*4
        self.space(4)
        self.index_xor(i)
        self.insert(i)
        release=1 if i else 16
        assert not any(self.marker[-release:])
        del self.marker[-release:]
        self.space(-release)
        word.extend(self.raw.pop())

def markers16(X,n):
    m=[0]*50
    ones=(1<<n)-1
    for i,x in enumerate(X):
        for j in range(16):
            v=ones
            for b in range(4):v&=x[8+b] if j>>b&1 else ones^x[8+b]
            assert not v&m[i+j]
            m[i+j]^=v
    return m
