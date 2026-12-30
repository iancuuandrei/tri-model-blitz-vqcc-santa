# SPDX-License-Identifier: Apache-2.0
"""Build a guarded ten-bit Full-XOR KMB family and check it after deserialization."""
from planes import *
from pathlib import Path
import numpy as np,sys,json,hashlib
import kickmix as km
from emitter import emit,prove
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def deltas(words,J):
    padded=np.pad(words,((0,0),(0,(-75)%J)))
    q=padded.reshape(len(words),-1,J).transpose(1,0,2).copy()
    q[1:]^=q[:-1]
    return q
def compile_plan(D,b,L,fn):
    A,J=D.shape;sel=(A-1).bit_length();width=b*J
    assert sel==10 and 1<=width<=63 and L in (3,4)
    start=sel+width;n=2**L-1;H=1<<(sel-L)
    # Complete the unused addresses by zero. A partial batch is already XORed with the incoming words.
    x=np.zeros(1<<sel,dtype=np.uint64)
    for t in range(J):x[:A]|=D[:,t].astype(np.uint64)<<(b*t)
    k=1
    while k<len(x):
        a=x.reshape(-1,2,k);a[:,1]^=a[:,0];k*=2
    cube=x.reshape(H,n+1)
    lo0=list(map(int,cube[0]));hi0=list(map(int,cube[:,0]))
    stats=dict(walsh_drops=0,relations=0,meet_calls=0,meet_hits=0,grouped_ccx=0,c4_ccx=0,c4_wins=0,low_bits=L)
    # High monomials in windows [1..63] and optionally [64..127].
    # Each new half contains all predecessor monomials with the top bit retained.
    windows=[]
    last=(L==4 and width==50)
    for a,z in ((1,63 if last else 64),(64,H)):
        if a>=z:continue
        labels=list(range(a,z));pool=plan(cube[labels,1:].copy(),n,fn,stats)
        valid=[]
        for y,h,v,g,fan in pool:
            if (y==v and g==h) or not fan:continue
            for i in bits(y):
                for j in bits(v):lo0[(i+1)|(j+1)]^=fan
            for i in bits(h):
                for j in bits(g):hi0[labels[i]|labels[j]]^=fan
            valid.append((y,h,v,g,fan))
        windows.append((labels,valid))
    lines=['plan 1','sel 10',f'words {J} {b}']
    def targets(x):return ' '.join(str(10+j) for j in bits(x))
    def cx(src,x):
        if x:lines.append(f'c {src} > '+targets(x))
    def create(wires,mask,idx):
        a=mask&-mask;b=mask^a
        assert b and b in wires and a in wires
        lines.append(f's {idx} = {wires[a]} * {wires[b]}')
        wires[mask]=idx
    for j in bits(lo0[0]):lines.append(f'l {10+j} ~ =')
    lo={1<<i:i for i in range(L)};q=start
    for j in range(1,n+1):
        if j not in lo:create(lo,j,q);q+=1
        cx(lo[j],lo0[j])
    peak=q
    for labels,pool in windows:
        hi={1<<i:L+i for i in range(sel-L)}
        end=q
        for h in labels:
            if h not in hi:create(hi,h,end);end+=1
            cx(hi[h],hi0[h])
        peak=max(peak,end)
        if peak>=128:raise OverflowError(f'{L}+{sel-L} needs {peak+1} qubits')
        def wire(l,h):return sum(1<<lo[x+1] for x in bits(l)) | sum(1<<hi[labels[t]] for t in bits(h))
        def fmt(m,q):return ' '.join(map(str,[q,*bits(m^(1<<q))]))
        for y,h,v,g,fan in pool:
            x,z=wire(y,g),wire(v,h)
            if not x&~z:x,z=z,x
            assert x&~z and z
            a=next(bits(x&~z));b0=next(bits(z))
            f=next(bits(fan));other=fan^(1<<f)
            lines.append(f's {10+f} = {fmt(x,a)} * {fmt(z,b0)}'+(' > '+targets(other) if other else ''))
        if last:
            # At J*b=50 the usual 4+6 construction is one wire too wide.
            # Monomial 62 has no remaining consumers, so erase it and
            # reuse the same wire to compute 63 as 31 times 32.
            slot=hi.pop(62)
            assert slot==end-1
            lines.append(f'e {slot}')
            lines.append(f's {slot} = {hi[31]} * {hi[32]}')
            cx(slot,hi0[63])
            for mask,fan in enumerate(cube[63,1:],1):
                fan=int(fan)
                if not fan:continue
                head=next(bits(fan));other=fan^(1<<head)
                lines.append(f's {10+head} = {lo[mask]} * {slot}'+(' > '+targets(other) if other else ''))
        lines.extend(f'e {i}' for i in reversed(range(q,end)))
    lines.extend(f'e {i}' for i in reversed(range(start,q)))
    lines.insert(3,f'scratch {peak-start}')
    stats.update(ccx=sum(a.startswith('s ') for a in lines),qubits=peak+1)
    return '\n'.join(lines)+'\n',stats
def negatives(c,target,state):
    # Mutations are made in memory, never saved as submission inputs.
    regs=c.register_data;s=len(regs['selection']);b=len(regs['word_0']);q=s+b*target.shape[1]
    ops=['X q0','X q9',f'X q{q}',f'X q{c.num_qubits-1}',f'X q{s}',f'X q{q-1}',f'CX q{s} q{s+1}',f'CX q{s} q0',f'CCX q{s} q1 q2','NEG if b0','Z q1 if b0',f'CZ q0 q4 if b0',f'CX q0 q{s}',f'CX q8 q{q-1}',f'CCX q0 q1 q{s}',f'CX q{s} q1\nCX q{s} q1']
    base=str(c).rstrip()+'\n'
    for k,change in enumerate(ops):
        bad=km.Circuit(change)
        try:prove(c,target,state=state,suffix=str(bad))
        except (ValueError,AssertionError):continue
        raise AssertionError(('accepted mutation',k))
    return len(ops)
def build(source,b,J,folder,synthetic=False,limit=None):
    assert __debug__
    root=Path(folder);root.mkdir(exist_ok=True)
    if synthetic:
        assert root.name.startswith('test_')
        words=np.random.default_rng(4130).integers(0,1<<(b-1),(1021,75),dtype=np.int64)
        words|=(words>>(b-2))<<(b-1)
    else:
        z=dict(np.load(source));words=z['angle_words']
        receipt=json.loads(Path(source).with_suffix('.screen.json').read_text())
        assert receipt['sha256']==sha(source) and receipt['pass_requested_gate'] and receipt['bits']==b
        assert len(words)==76+int(np.prod(z['U'].shape[:2]))
        assert words.shape[1]==75 and np.all((0<=words)&(words<(1<<b)))
        np.savez(root/'submission.npz',**z)
    fn=load_meet();rows=[];count=0
    for k,target in enumerate(deltas(words,J)):
        if limit and k>=limit:break
        versions=[]
        for split in (4,3):
            try:txt,meta=compile_plan(target,b,split,fn)
            except OverflowError:continue
            versions.append((meta['ccx'],meta,txt))
        assert versions,'batch too wide for either schedule'
        cost,meta,txt=min(versions,key=lambda z:z[0])
        path=Path(folder+'-plans');path.mkdir(exist_ok=True)
        pf=path/f'angle_k_{k}.plan';pf.write_text(txt)
        f=root/f'angle_k_{k}.kmb';c=emit(pf)
        c.to_file(f,format='kmb')
        c=km.Circuit.from_file(f,format='kmb')
        state=[]
        report=prove(c,target,remember=state)
        assert report['ccx']==cost and report['qubits']==meta['qubits']
        nbad=negatives(c,target,state)
        report.update(k=k,sha256=sha(f),plans=[x[1] for x in versions],chosen_split=meta['low_bits'],mutations_rejected=nbad)
        print(k,cost,meta,flush=True)
        count+=nbad;rows.append(report)
    proof=dict(synthetic=synthetic,ccx_per_pass=sum(r['ccx'] for r in rows),max_qubits=max(r['qubits'] for r in rows),loaders=rows,mutations_rejected=count,words=J,brot=b,addresses=len(words))
    Path(folder+'.proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('summary',len(rows),proof['ccx_per_pass'],proof['max_qubits'],count,flush=True)
if __name__=='__main__':
    source,b,j,out,*extra=sys.argv[1:]
    build(source,int(b),int(j),out,source=='test',int(extra[0]) if extra else None)



