# SPDX-License-Identifier: Apache-2.0
"""Independent v2 packet readback. Two bit slices per address, one per incoming state."""
from pathlib import Path
import numpy as np
import struct,hashlib,zipfile,json,random,sys,collections
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(z):
    x=np.zeros((len(z['angle_words']),76));x[:,0]=1.
    for i,(p,c) in enumerate(z['tree_edges']):
        t=z['angle_words'][:,i]*(np.pi/(1<<(int(z.get('brot',7))-1)))
        x[:,c]=np.sin(t)*x[:,p];x[:,p]*=np.cos(t)
    return x
def parse(x,J,B):
    assert x[:16].hex()=='d750c7d5c329d326e3cc9f6834f2b8bf'
    ver,nq,nb,nreg,nop,n3,n2,n1,nbit,ncond,na,nt,nchar=struct.unpack_from('<4I9Q',x,16)
    assert (ver,nreg,na,nt,nchar)==(2,J+1,0,0,0) and 11+B*J<=nq<=128
    p=104
    def read(want):
        nonlocal p
        kind,n=struct.unpack_from('<QQ',x,p);p+=16
        assert kind==want and p+n<=len(x)
        p+=n;return memoryview(x)[p-n:p]
    for j in range(-1,J):
        b=read(0);ln,n=struct.unpack_from('<II',b)
        name='selection'if j<0 else f'word_{j}'
        assert bytes(b[8:8+ln]).decode()==name
        start=0 if j<0 else 11+j*B
        assert n==(11 if j<0 else B)
        assert list(b[8+ln:].cast('I'))==[0x80000000+i for i in range(start,start+n)]
    codes=read(1);assert len(codes)==nop
    s=[read(i).cast('I')for i in range(2,10)]
    assert list(map(len,s))==[n3,n3,n3,n2,n2,n1,nbit,ncond]
    assert not read(10) and bytes(read(11))==bytes(8) and p==len(x)
    assert all(max(v,default=-1)<nq for v in s[:6])
    assert all(max(v,default=-1)<nb for v in s[6:])
    it=list(map(iter,s))
    gates=[];seen=set()
    for op in codes:
        assert op in (17,33,49,80,128,144,160)
        n=(op>>4)&3;j=(6,5,3,0)[n]
        a=[next(it[r])for r in range(j,j+n)]
        assert len(set(a))==n
        mark=0
        if op==80:
            mark=next(it[6]);assert mark not in seen;seen.add(mark)
        elif op>=128:
            mark=next(it[7]);assert mark in seen
        gates.append((op,*(a+[0]*(3-n)),mark))
    assert seen==set(range(nb)) and all(next(v,None)==None for v in it)
    return gates,nq,nb
def vec(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def table(word,b):
    return [vec((w>>i)&1)for w in word.T for i in range(b)]
def prove(x,k,b,J,l,r,mutations):
    gates,nq,nb=parse(x,J,b)
    n=len(l);full=(1<<(2*n))-1
    addr=[vec((np.arange(n)>>j)&1)for j in range(11)]
    base=[v|(v<<n)for v in addr]
    left,right=table(l,b),table(r,b)
    state=base+[a^b0<<n for a,b0 in zip(left,right)]+[0]*(nq-11-b*J)
    want=base+[b0^a<<n for a,b0 in zip(left,right)]+[0]*(nq-11-b*J)
    assert len(state)==nq
    def test(omit=-1):
        q=state.copy();sign=[0]*nb
        for i,(op,a,c,t,m) in enumerate(gates):
            if i==omit:continue
            if op==33:q[c]^=q[a]
            elif op==49:q[t]^=q[a]&q[c]
            elif op==17:q[a]^=full
            elif op==80:sign[m]=q[a];q[a]=0
            elif op==160:sign[m]^=q[a]&q[c]
            elif op==144:sign[m]^=q[a]
            else:sign[m]^=full
        broken=0;phase=0
        for a,b0 in zip(q,want):broken|=a^b0
        for s in sign:phase|=s
        return broken,phase
    assert test()==(0,0),k
    edge=11+b*J
    classes={'phase':[i for i,g in enumerate(gates)if g[0]==160],
             'word':[i for i,(op,a,c,t,m)in enumerate(gates)if op==33 and (11<=a<edge or 11<=c<edge)],
             'nonlinear':[i for i,g in enumerate(gates)if g[0]==49],
             'restore':[i for i,(op,a,c,t,m)in enumerate(gates)if op==33 and (a<11 or c<11)]}
    used=set()
    for typ,indices in classes.items():
        # Perturb five distinct, consequential gates of each kind. Record
        # the indices, forward/reverse support and value/phase diagnostics.
        if typ=='word':order=indices[:12]+indices[-12:]+indices
        else:
            order=indices.copy();random.Random(k+123).shuffle(order)
        count=0
        for i in order:
            if i in used:continue
            a,p=test(i)
            if not (a|p):continue
            if typ=='phase':assert not a and p
            used.add(i)
            mutations.append(dict(k=k,deleted=i,kind=typ,gate=gates[i],
                forward=((a|p)&((1<<n)-1)).bit_count(),reverse=((a|p)>>n).bit_count(),
                value=a.bit_count(),phase=p.bit_count()))
            count+=1
            if count==5:break
        assert count==5
    return dict(k=k,sha256=sha(x),qubits=nq,ops=len(gates),ccx=sum(g[0]==49 for g in gates),
        hmr=nb,word_controlled_ccx=sum(op==49 and (11<=a<edge or 11<=c<edge) for op,a,c,t,m in gates),
        forward=n,reverse=n,phase_coefficients_zero=True,selection_restored=True,scratch_zero=True,
        phase_checks=nb*n*2,z_pow=0)
def check():
    out=Path('best');src=out/'submission.npz';z=dict(np.load(src))
    b=int(z.get('brot',7));J=b-2;n=len(z['angle_words'])
    raw=Path('green.npz'if b==8 else 'guarded.npz')
    assert sha(raw.read_bytes())==('64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec'if b==8 else 'aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8')
    base=dict(np.load(raw))
    assert all(np.array_equal(z[k],v)for k,v in base.items()if k not in ('W','H2_I','angle_words'))
    x,y=decode(base),decode(z)
    err=np.minimum(abs(x-y).max(1),abs(x+y).max(1))
    assert err.max()<1.e-13
    w=z['angle_words']
    assert np.all((w>=0)&(w<(1<<b))) and w.shape==(n,75)
    new=np.pad(w,((0,0),(0,(-75)%J))).reshape(n,-1,J).transpose(1,0,2)
    prev=np.zeros_like(new[0]);rows=[];bad=[]
    for k,target in enumerate(new):
        data=(out/f'angle_k_{k}.kmb').read_bytes()
        rows.append(prove(data,k,b,J,prev,target,bad));prev=target
    assert len(bad)>=240 and len(list(out.iterdir()))==len(new)+1
    with zipfile.ZipFile('best.zip','w') as f:
        for path in sorted(out.iterdir()):
            h=zipfile.ZipInfo(path.name,(2026,1,1,0,0,0))
            h.create_system=3;h.external_attr=0o100644<<16
            f.writestr(h,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    diag=dict(loaders=rows,ccx_per_pass=sum(r['ccx']for r in rows),max_width=max(r['qubits']for r in rows),
              transitions=2*n*len(rows),phase_checks=sum(r['phase_checks']for r in rows),negative_rejections=len(bad),
              input_sha256=sha(raw.read_bytes()),submission_npz_sha256=sha(src.read_bytes()),zip_sha256=sha(Path('best.zip').read_bytes()),
              gauge_component_bound=float(err.max()),changed_cells=int((w!=base['angle_words']).sum()))
    print({k:v for k,v in diag.items()if k!='loaders'},flush=True)
    Path('best.proof.json').write_text(json.dumps(diag,indent=2))
    Path('negatives.json').write_text(json.dumps(bad,indent=1))
if __name__=='__main__':check()
