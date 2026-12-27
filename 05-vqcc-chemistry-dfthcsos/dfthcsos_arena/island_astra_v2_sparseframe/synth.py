"""Measured four-way factored positive-polarity Reed-Muller XOR oracle.

The high address h = a >> 2 runs over the order ideal [0,994).
The low selectors x,y choose a base value and three Boolean derivatives.
Every phase depends on selection only, including early releases of ANDs.
"""
from pathlib import Path
from collections import Counter
import json
import numpy as np

def ones(mask):
    while mask:
        q=mask&-mask
        yield q.bit_length()-1
        mask^=q

def mobius(values):
    out=list(values)
    step=1
    while step<len(out):
        for first in range(step,len(out),2*step):
            for i in range(first,min(len(out),first+step)):
                out[i]^=out[i-step]
        step*=2
    return out

def deltas(words,bits):
    assert words.ndim==2 and words.shape[1]==75 and len(words)%4==0
    assert words.min()>=0 and words.max()<1<<(bits-1)
    last=np.zeros(len(words),np.int64)
    for k in range(0,75,3):
        packed=(words[:,k:k+3].astype(np.int64)<<np.arange(0,3*bits,bits)).sum(axis=1)
        yield (packed^last).tolist()
        last=packed

class Writer:
    def __init__(self,bits,record=True,rows=3976):
        self.bits=bits
        self.sel=(rows-1).bit_length()
        self.hi=self.sel-2
        self.top=self.sel+3*bits
        self.peak=self.top
        self.lines=[] if record else None
        self.count=Counter()
        self.pending=0
        self.repair=[0]*(rows//4)
        if record:
            for i in range(4):
                name="selection" if i==0 else f"word_{i-1}"
                self.lines.append(f'REGISTER r{i} "{name}"')
                start=0 if i==0 else self.sel+(i-1)*bits
                for q in range(start,start+(self.sel if i==0 else bits)):
                    self.lines.append(f"APPEND_TO_REGISTER q{q} r{i}")

    def emit(self,op,*qs,bit=None):
        self.count[op]+=1
        if qs:
            self.peak=max(self.peak,max(qs)+1)
        if self.lines is not None:
            tail="" if bit is None else (f" b{bit}" if op=="HMR" else f" if b{bit}")
            self.lines.append(op+''.join(f' q{q}' for q in qs)+tail)

    def toggle(self,src,data):
        for t in ones(data):
            if src is None: self.emit('X',self.sel+t)
            else: self.emit('CX',src,self.sel+t)

    def product(self,a,b,t):
        self.emit('R',t)
        self.emit('CCX',a,b,t)

    def cancel(self,a,b,t):
        self.emit('HMR',t,bit=0)
        self.emit('CZ',a,b,bit=0)

    def end_product(self,a,b,data):
        # Linear conjugation makes a single Toffoli fan out to all targets.
        if not data: return
        i=(data&-data).bit_length()-1
        other=data^(1<<i)
        self.toggle(self.sel+i,other)
        self.emit('CCX',a,b,self.sel+i)
        self.toggle(self.sel+i,other)

    def delayed(self,q,m):
        self.pending+=1
        self.emit("HMR",q,bit=self.pending)
        self.repair[m]|=1<<(self.pending-1)

    def expand(self,coeff,rank):
        free=list(range(127,self.top+rank-1,-1))
        if len(free)<(self.hi+1)//2: raise ValueError('Not enough ladder qubits')
        def visit(mask,src):
            self.toggle(src,coeff[mask])
            nxt=mask.bit_length()
            released=False
            for i in reversed(range(nxt,self.hi)):
                child=mask|(1<<i)
                if child>=len(coeff): continue
                q=i+2
                if src is None:
                    visit(child,q)
                elif not free:
                    assert i==self.hi-1
                    self.end_product(src,q,coeff[child])
                else:
                    t=free.pop()
                    self.product(src,q,t)
                    # Only the last child may reuse the parent's wire.
                    if i==nxt and i<self.hi-1 and mask.bit_count()>1:
                        self.delayed(src,mask)
                        free.append(src)
                        released=True
                    gone=visit(child,t)
                    if not gone:
                        if released:
                            self.delayed(t,child)
                        else:
                            self.cancel(src,q,t)
                        free.append(t)
            return released
        visit(0,None)
        assert sorted(free)==list(range(self.top+rank,128))

    def phase(self):
        if self.hi!=10:
            return self.stream_phase()
        # Every h-monomial is the product of at most two five-bit monomials.
        # Each bank has 2**5-6 = 26 nonlinear terms.
        pools=[];remove=[]
        for start in [2,7]:
            refs={0:None,**{1<<j:start+j for j in range(5)}}
            for m in range(1,32):
                if m in refs: continue
                low=m&-m
                t=self.top+len(remove)
                args=refs[low],refs[m^low],t
                self.product(*args);remove.append(args);refs[m]=t
            pools.append(refs)
        for mask,syndrome in enumerate(self.repair):
            args=[q for q in (pools[0][mask&31],pools[1][mask>>5]) if q is not None]
            for bit in ones(syndrome):
                self.emit(('NEG','Z','CZ')[len(args)],*args,bit=bit+1)
        for args in reversed(remove):self.cancel(*args)

    def stream_phase(self):
        # A reusable low bank and a depth-first high bank fit even at hi=12.
        n=self.hi//2
        refs={0:None,**{1<<j:2+j for j in range(n)}}
        remove=[]
        for m in range(1,1<<n):
            if m in refs:continue
            k=m&-m
            args=(refs[k],refs[m^k],self.top+len(remove))
            self.product(*args);refs[m]=args[-1];remove.append(args)
        def rec(start,h,src,tmp):
            for m,ctrl in refs.items():
                if h+m>=len(self.repair):continue
                args=[p for p in (src,ctrl) if p is not None]
                for bit in ones(self.repair[h+m]):
                    self.emit(('NEG','Z','CZ')[len(args)],*args,bit=bit+1)
            for i in range(start,self.hi):
                if src is None:
                    rec(i+1,1<<i,i+2,tmp)
                else:
                    self.product(src,i+2,tmp)
                    rec(i+1,h|(1<<i),tmp,tmp+1)
                    self.cancel(src,i+2,tmp)
        rec(n,0,None,self.top+len(remove))
        for args in reversed(remove):self.cancel(*args)

def coefficients(delta,bits):
    assert len(delta)%4==0
    base=delta[::4]
    diff=[[a^b for a,b in zip(base,delta[1::4])],
          [a^b for a,b in zip(base,delta[2::4])],
          [a^b^c^d for a,b,c,d in zip(base,delta[1::4],delta[2::4],delta[3::4])]]
    data=mobius(base)
    taps=[]
    for branch,bank in enumerate(diff):
        positions=list(ones(int(np.bitwise_or.reduce(bank))))
        loc=len(taps)
        taps.extend((branch,k) for k in positions)
        for i,item in enumerate(mobius(bank)):
            lane=sum(((item>>k)&1)<<j for j,k in enumerate(positions))
            data[i]|=lane<<(3*bits+loc)
    return data,taps

def synthesize(delta,bits,record=True):
    c=Writer(bits,record,len(delta))
    coeff,taps=coefficients(delta,bits)
    c.expand(coeff,len(taps))
    xy=c.top+len(taps)
    c.product(0,1,xy)
    for j,(branch,k) in enumerate(taps):
        c.emit('CCX',(0,1,xy)[branch],c.top+j,c.sel+k)
    c.cancel(0,1,xy)
    extra=c.pending
    for j in range(len(taps)):
        c.emit('HMR',c.top+j,bit=extra+1+j)
    for i,m in enumerate(coeff):
        c.repair[i]|=(m>>(3*bits))<<extra
    c.phase()
    assert c.peak<=128 and c.count['Z_POW']==0
    return c

def build(source='submission_sparseframe/submission.npz',out='rebuilt',kmx=False):
    if not kmx: import kickmix as km
    folder=Path(out).resolve()
    assert folder.is_relative_to(Path(__file__).resolve().parent)
    folder.mkdir(exist_ok=True)
    if list(folder.glob('angle_k_*')): raise FileExistsError(folder)
    with np.load(source) as a:
        bits=int(a['bits']) if 'bits' in a else 10
        z=a['angle_words']
        extra=dict(bits=bits) if bits!=10 else {}
        np.savez(folder/'submission.npz',**extra,**{k:a[k] for k in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges','angle_words')})
    stats=[]
    for k,delta in enumerate(deltas(z,bits)):
        c=synthesize(delta,bits)
        text='\n'.join(c.lines)+'\n'
        if kmx:
            (folder/f'angle_k_{k}.kmx').write_bytes(text.encode('ascii'))
        else:
            obj=km.Circuit(text)
            assert obj.num_qubits==c.peak
            assert obj.operation_statistics().num_toffoli_like==c.count['CCX']
            obj.to_file(folder/f'angle_k_{k}.kmb',format='kmb')
        stats.append(dict(k=k,qubits=c.peak,early=c.pending,counts=dict(c.count)))
        print('built',k,c.peak,c.count['CCX'],flush=True)
    (folder.parent/(folder.name+'_costs.json')).write_text(json.dumps(stats,indent=2)+'\n')

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--kmx',action='store_true')
    parser.add_argument('--source',default='submission_sparseframe/submission.npz')
    parser.add_argument('--out',default='rebuilt')
    build(**vars(parser.parse_args()))
