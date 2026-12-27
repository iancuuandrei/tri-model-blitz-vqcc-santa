# SPDX-License-Identifier: Apache-2.0
"""Generate unconditional Full-XOR KMB loaders for 6-word batches."""
from dictionary import plan
from bank import build
from rank import deltas
from linear import *
import kmb,hashlib,zipfile,shutil
from math import ceil

def hashfile(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def archive(out,files):
    with zipfile.ZipFile(out,'w') as z:
        for path,name in sorted(files,key=lambda x:x[1]):
            record=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            record.create_system=3;record.external_attr=0o100644<<16
            z.writestr(record,Path(path).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)

class Writer:
    def __init__(self,ns,b,low,H):
        self.ns=ns;self.b=b;self.low=low;self.H=H
        self.lines=[];self.meas=0;self.ccx=0
        self.M=1<<low
        self.L={k:sum(((i>>k)&1)<<i for i in range(self.M)) for k in range(low)}
        self.release=[]
    def op(self,op,*q,m=None):
        assert len(set(q))==len(q) and all(0<=i<128 for i in q)
        self.ccx+=op=='CCX'
        tail='' if m is None else (' b' if op=='HMR' else ' if b')+str(m)
        self.lines.append(op+''.join(' q'+str(i) for i in q)+tail)
    def erase(self,q,terms):
        m=self.meas;self.meas+=1
        self.op('HMR',q,m=m)
        for t in terms:
            if len(t)==2:self.op('CZ',*t,m=m)
            elif t[0]==128:self.op('NEG',m=m)
            else:self.op('Z',t[0],m=m)
    def xor(self,q,src):
        if src==128:self.op('X',q)
        else:self.op('CX',src,q)
    def fan(self,q,fan):
        for j in bits(fan):self.xor(self.ns+j,q)
    def product(self,a,b,t,fan=0):
        # Linear basis change on *controls only*. The first pivot is
        # absent from the second form, so both can be restored exactly.
        mask=(1<<128)-1
        if not (a&~b&mask):a,b=b,a
        x=next(bits(a&~b&mask));y=next(bits(b&mask))
        left=list(bits(a^(1<<x)));right=list(bits(b^(1<<y)))
        for k in left:self.xor(x,k)
        for k in right:self.xor(y,k)
        if fan.bit_count()==1:self.op('CCX',x,y,self.ns+next(bits(fan)))
        else:
            self.op('CCX',x,y,t)
            if fan:
                self.fan(t,fan)
                self.erase(t,[(x,y)])
        for k in reversed(right):self.xor(y,k)
        for k in reversed(left):self.xor(x,k)
    def create_low(self,lo):
        inv={1<<j:j for j in range(self.low)}
        for m in range(1,self.M):
            if m in inv:continue
            u=m&-m;v=m^u
            x,y=inv[u],inv[v]
            t=lo[len(self.release)]
            self.op('CCX',x,y,t)
            self.release.append((t,[(x,y)]))
            self.L[t]=self.L[x]&self.L[y];inv[m]=t
        self.lowspan={}
        for i,x in self.L.items():add(self.lowspan,x,1<<i)
    def emit(self,base,events,vals,terms):
        # Reconstruct the residual after all mixed products. It must
        # separate exactly into a low table and a high table.
        hi=list(base.values());loc=list(base)
        for ev in events:
            if ev[0]=='A':hi.append(ev[4]);loc.append(ev[1])
        HS=span(hi)
        residual=vals.copy()
        def lift(x):return ((1<<self.M)-1)*sum(1<<(self.M*j) for j in bits(x))
        def repeat(x):return x*sum(1<<(self.M*j) for j in range(self.H))
        for y,z,h,g,fan in terms:
            v=(repeat(y)^lift(h))&(repeat(z)^lift(g))
            for i in bits(fan):residual[i]^=v
        highfan=[0]*len(hi);lowfan=[0]*self.M
        for i,v in enumerate(residual):
            h=sum(((v>>(j*self.M))&1)<<j for j in range(self.H))
            l=v^lift(h)
            assert l==repeat(l&((1<<self.M)-1))
            for j in bits(solve(HS,h)):highfan[j]|=1<<i
            for j in bits(l&((1<<self.M)-1)):lowfan[j]|=1<<i
        ptr=len(base)
        for i,x in enumerate(base):self.fan(x,highfan[i])
        for ev in events:
            code,*args=ev
            if code=='A':
                t,a,b,_=args
                self.product(a,b,t)
                self.fan(t,highfan[ptr]);ptr+=1
            elif code=='M':self.erase(*args)
            elif code=='C':self.op('CX',*args)
            elif code=='L':
                self.create_low(*args)
                for k in range(1,self.M):
                    for z in bits(solve(self.lowspan,1<<k)):self.fan(z,lowfan[k])
            elif code=='X':self.op('X',*args)
            elif code=='D':
                for t,terms in self.release[::-1]:self.erase(t,terms)
                self.release.clear()
            elif code=='P':
                y,z,a,b,fan,t=args
                self.product(a^solve(self.lowspan,y),b^solve(self.lowspan,z),t,fan)
            else:raise ValueError(code)
        assert ptr==len(hi)
        for t,terms in self.release[::-1]:self.erase(t,terms)
        return kmb.encode(self.lines,self.ns,self.b)
def one(d,b,k,low):
    ns=(len(d)-1).bit_length()
    H=ceil(len(d)/(1<<low))
    seed=717+k*139
    terms,r,vals=plan(d,b,low,seed)
    t0=time.monotonic()
    for attempt in range(20):
        try:
            base,events,stats=build(H,ns,b,low,terms,6411+601*k+attempt)
            break
        except ValueError as ex:print('retry',k,attempt,ex,flush=True)
    else:raise RuntimeError('high cache search failed')
    w=Writer(ns,b,low,H)
    buf=w.emit(base,events,vals,terms)
    assert w.ccx==len(terms)+stats['high']+(1<<low)-low-1
    row=dict(k=k,selector=f'{low}+{ns-low}',ccx=w.ccx,rank=r,hmr=w.meas,ops=len(w.lines),
             qubits=int.from_bytes(buf[20:24],'little'),pairs=len(terms),attempt=attempt,
             sha256=hashlib.sha256(buf).hexdigest(),**stats)
    print('loader',k,r,w.ccx,stats['high'],row['qubits'],'seconds',round(time.monotonic()-t0,1),flush=True)
    return row,buf

def run(name,folder,low,indices):
    p=Path(folder);p.mkdir(exist_ok=True)
    shutil.copyfile(name+'-measured.npz',p/'submission.npz')
    f=np.load(p/'submission.npz',allow_pickle=False)
    b=int(f['brot'])
    out=[]
    for k,d in enumerate(deltas(f['angle_words'])):
        if indices and k not in indices:continue
        row,buf=one(d,b,k,low)
        (p/f'angle_k_{k}.kmb').write_bytes(buf)
        out.append(row)
        Path(folder+'.compile.json').write_text(json.dumps(dict(loaders=out,ccx=sum(h['ccx'] for h in out),rank=sum(h['rank'] for h in out)),indent=2))
    if len(out)==13:
        files=[(f,f.name) for f in p.iterdir()]
        assert len(files)==14
        archive(folder+'.zip',files)
        print('DONE',folder,sum(h['ccx'] for h in out),hashfile(folder+'.zip'),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),list(map(int,sys.argv[4:])))

