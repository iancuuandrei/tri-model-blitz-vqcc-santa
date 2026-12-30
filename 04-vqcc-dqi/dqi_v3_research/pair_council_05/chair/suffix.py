# SPDX-License-Identifier: Apache-2.0
"""A complete two-window suffix circuit, conditional on both higher prefixes.
Combines the Gemini Artin-Schreier shift and the Astra rank chain. Uses no external prefix controls.
"""
from pathlib import Path
from functools import lru_cache
import sys,runpy,json,time,psutil
from anchors import BASE,inputs,directed,sha,vmul,np
from check import pack
G=runpy.run_path(str(BASE/'gemini_geometry'/'check.py'))
A=runpy.run_path(str(BASE/'astra_selector'/'check.py'))
G["apply_controlled_shift"].__globals__["build_as_basis_ops"]=lru_cache(None)(G["build_as_basis_ops"])

class Sim(G["BitGateSim"]):
    # All wire indices enter the transcript including indices above 255.
    def _ev(self,op,i=65535,j=65535,k=65535):
        self.o[op]+=1
        self.hash.update(bytes((self.kinds[op],))+i.to_bytes(2,'little')+j.to_bytes(2,'little')+k.to_bytes(2,'little'))
    def mc(self,controls,t):
        k=len(controls)
        if k==0:self.x(t);return
        if k==1:self.cx(controls[0],t);return
        if k==2:self.ccx(*controls,t);return
        p=A['path'](k-2,min(k-2,len(self.free)))
        at={}
        for i,j in enumerate(p+p[::-1]):
            l,r=(at[j-1] if j else controls[0]),controls[j+1]
            if j in at:self.remove_and(at.pop(j),l,r)
            else:
                at[j]=self.alloc()
                self.ccx(l,r,at[j])
            if i+1==len(p):self.ccx(at[k-3],controls[-1],t)
        assert not at
    def increment(self,c,ctrl,subtract):
        for i in (range(len(c)) if subtract else reversed(range(len(c)))):
            self.mc(ctrl+c[:i],c[i])
    def seed(self,d,c,a,b,second,undo):
        # C = -1 - [second and prefix_equal] + [translated zero] + [second and double zero].
        # The equality flag is temporary. Count a second zero exactly when needed.
        def zero():
            if undo and second:self.cx(c[1],c[0])
            for i in (reversed(range(1+int(second))) if undo else range(1+int(second))):
                for t in d[i]:self.x(t)
                self.mc(d[i]+([c[0]] if i else []),c[i])
                for t in d[i]:self.x(t)
            if second and not undo:self.cx(c[1],c[0])
        def offset():
            if second:
                for x,y in zip(a,b,strict=True):self.cx(x,y);self.x(y)
                e=self.alloc()
                self.mc(b,e)
                self.increment(c,[e],not undo)
                self.mc(b,e)
                self.release(e)
                for x,y in zip(a,b,strict=True):self.x(y);self.cx(x,y)
            self.increment(c,[],not undo)
        if undo:offset();zero()
        else:zero();offset()
    def probe(self,d,y):
        for j,(const,row) in enumerate(G["linear_eval_masks"](len(d),y)):
            t=d[0][j]
            if not const:self.x(t)
            for k,b in row:
                if k:self.cx(d[k][b],t)
                else:assert j==b
    def visit(self,d,c,y,out):
        # Omit the high rank bit. The last carry is written through a conjugated output bit.
        m=len(c);K=min(len(self.free),m+10)
        self.probe(d,y)
        loc=dict(enumerate(d[0]+c))
        for op,i,j,k in A['compile_line'](m,K,False):
            if op=='T':
                assert k not in loc
                loc[k]=self.alloc()
                self.ccx(loc[i],loc[j],loc[k])
            elif op=='H':self.remove_and(loc.pop(k),loc[i],loc[j])
            elif op=='X':self.cx(loc[i],loc[k])
            elif op=='A':continue
            elif op=='B':
                if out:
                    bits=[t for b,t in enumerate(out) if (y>>b)&1]
                    for t in bits[1:]:self.cx(bits[0],t)
                    self.ccx(loc[i],loc[j],bits[0])
                    for t in bits[1:]:self.cx(bits[0],t)
            else:raise AssertionError(op)
        assert len(loc)==12+m
        self.probe(d,y)
    def window(self,d,u,v,m,second):
        c=self.alloc(m)
        self.seed(d,c,u[m:],v[m:],second,False)
        for y in range(1,1<<m):
            self.visit(d,c,y,v[:m] if second else u[:m])
        # Complementing the counter conjugates an increment into its inverse.
        for t in c:self.x(t)
        for y in reversed(range(1,1<<m)):self.visit(d,c,y,None)
        for t in c:self.x(t)
        self.seed(d,c,u[m:],v[m:],second,True)
        for t in c:self.release(t)
    def suffix(self,r,m):
        d=[list(range(12*j,12*j+12)) for j in range(r)]
        u=list(range(12*r,12*r+12));v=list(range(12*r+12,12*r+24))
        def shift(w):
            for j in range(m,12):G['apply_controlled_shift'](self,d,w[j],r,1<<j)
        shift(u)
        self.window(d,u,v,m,False)
        for j in range(m,12):self.cx(u[j],v[j])
        shift(v)
        for j in range(m,12):self.cx(u[j],v[j])
        self.window(d,u,v,m,True)
        shift(v)
        return self.stats()

def trial(d,x,m,full):
    n,r=d.shape
    mask=(1<<m)-1
    prefixes=x[:,:2] & np.uint16(4095-mask)
    high=prefixes.copy()
    # Test arbitrary suffix target starts, not just a pair of clean fields.
    extra=np.empty_like(high)
    extra[:,0]=np.arange(n,dtype=np.uint32)&mask
    extra[:,1]=(np.arange(n,dtype=np.uint32)*7+5)&mask
    high ^= extra
    before=pack(d)+pack(high)
    after=pack(d)+pack(x[:,:2]^extra)
    flat=lambda z:[v for group in z for v in group]
    src=flat(before);dst=flat(after)
    live=A['live'](r)+24
    for a,b in [(src,dst),(dst,src)]:
        sim=Sim(a,n,876-live,live)
        st=sim.suffix(r,m)
        assert sim.v[:len(a)]==b,(r,m,next(i for i,s in enumerate(a) if sim.v[i]!=b[i]))
        assert st['Q']<=876 and st['HMR_lanes_checked']==n*st['ops']['HMR']
        if a is src:prior=st
        else:assert st==prior
    return dict(r=r,bits=m,known_prefix_bits=2*(12-m),T_each=st['T'],Q=st['Q'],HMR_each=st['ops']['HMR'],
        opcodes=st['ops'],transcript=st['ledger_sha256'],prefix_mismatch_count=int((prefixes[:,0]!=prefixes[:,1]).sum()),
        cohort=n,locator_hash=sha(d[:102440].copy()) if full else None,errors=0)
def main():
    fast='--fast' in sys.argv
    data=directed() if fast else inputs()
    x=data[:,:35]
    ref=json.loads((BASE/'receipts'/'numerator_chain.json').read_text())['VERIFIED']
    rows=[]
    d=np.ones((len(data),1),np.uint16)
    start=time.monotonic()
    for r in range(1,36):
        y=x[:,35-r]
        new=np.zeros((len(data),r+1),np.uint16)
        new[:,1:]=d;new[:,:r]^=vmul(d,y[:,None])
        d=new
        if r<9 or not r%2:continue
        if fast and r not in (9,25,35):continue
        options=(2,3,4) if fast else (3,)
        for m in options:
            row=trial(d[:,:r],x[:,35-r:],m,not fast)
            if not fast:assert row["locator_hash"]==ref['cuts'][str(r)][0]
            print("VERIFIED suffix",r,m,row['T_each'],row['Q'],round(time.monotonic()-start,1),flush=True)
            rows.append(row)
    if fast:return
    assert sha(data[:102440])==ref['pair_sha256']
    info=dict(scope="XOR 3 lower bits given both 9-bit prefixes in their targets. No prefix cost or implementation claimed.",
        weighted=102400,common_directed=40,additional_directed=len(data)-102440,cohort=ref['pair_sha256'],rows=rows,
        T_both=sum(2*r['T_each'] for r in rows),Q=max(y['Q'] for y in rows),weighted_HMR_coefficients=204800*sum(t['HMR_each'] for t in rows),
        errors=0,unpaid_HMR=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    print("VERIFIED suffix both",info['T_both'],flush=True)
    (BASE/'receipts'/'suffix.json').write_text(json.dumps(dict(VERIFIED=info),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
