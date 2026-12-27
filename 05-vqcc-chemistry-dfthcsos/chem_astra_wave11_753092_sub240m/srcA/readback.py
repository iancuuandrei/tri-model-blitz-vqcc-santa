# SPDX-License-Identifier: Apache-2.0
"""Independent linear-time audit of all KMB payloads and physical product ranks.
Needs only NumPy, Python 3.13 and the delivered best.zip."""
from collections import Counter
import hashlib,io,struct,sys,zipfile,json
from pathlib import Path
import numpy as np
def rank(val,n,low):
    w=1<<low
    # h changes along the complete rows. Only the original coordinates count.
    mask=(1<<w)-1;first=val&mask;x=[0]*w;t=0
    for i in range(1,n//w):
        col=(val>>(w*i))&mask
        col^=first
        if col&1:col^=mask
        while col:
            j=col.bit_length()-1
            if not x[j]:x[j]=col;t+=1;break
            col^=x[j]
    return t
def check(raw,d,k,b):
    n=len(d);J=d.shape[1];stop=11+b*J
    pack=lambda a:int.from_bytes(np.packbits(a,bitorder='little'),'little')
    init=[pack((np.arange(n)>>i)&1)for i in range(11)]
    incoming=[1<<(n+i) for i in range(b*J)]
    requested=[incoming[i]^pack((d[:,i//b]>>(i%b))&1)for i in range(b*J)]
    full=(1<<n)-1
    assert raw[:16].hex()=='d750c7d5c329d326e3cc9f6834f2b8bf'
    version,qc,bc,nreg,ops,t,u,v,meas,nphase,a0,a1,a2=struct.unpack_from('<4I9Q',raw,16)
    assert version==2 and stop<=qc<=128 and nreg==J+1 and not (a0|a1|a2)
    cursor=104
    def read(packet):
        nonlocal cursor
        ident,num=struct.unpack_from('<QQ',raw,cursor)
        cursor+=16;assert ident==packet and cursor+num<=len(raw)
        cursor+=num
        return raw[cursor-num:cursor]
    for i in range(-1,J):
        p=read(0);ln,cnt=struct.unpack_from('<II',p)
        name='selection' if i<0 else 'word_'+str(i)
        assert len(p)==8+ln+4*cnt and p[8:8+ln].decode()==name
        start=0 if i<0 else 11+b*i;num=11 if i<0 else b
        assert cnt==num and list(struct.unpack_from('<%dI'%cnt,p,8+ln))==[0x80000000+i for i in range(start,start+num)]
    code=read(1);assert len(code)==ops
    S=[memoryview(read(j)).cast('I')for j in range(2,10)]
    assert list(map(len,S))==[t,t,t,u,u,v,meas,nphase]
    assert not read(10) and read(11)==bytes(8) and cursor==len(raw)
    it=[iter(x)for x in S];m={}
    wires=init+incoming+[0]*(qc-stop)
    hist=Counter();fans=[];pending={};sel=3 if b==8 or k in (0,1,5,7,11) else 4
    def safe(q):assert q<qc and not 11<=q<stop and 0<=wires[q]<=full
    for op in code:
        assert op in (17,33,49,80,128,144,160)
        if op==17:
            q=next(it[5]);wires[q]^=full
        elif op==33:
            x,y=next(it[3]),next(it[4]);safe(x);assert x!=y
            wires[y]^=wires[x]
            if 11<=y<stop and x in pending:fans[pending[x]][1]^=1<<(y-11)
            elif y in pending:pending.pop(y)
        elif op==49:
            x,y,z=next(it[0]),next(it[1]),next(it[2]);safe(x);safe(y)
            assert x!=y and x!=z and y!=z
            value=wires[x]&wires[y]
            r=rank(value,n,sel);hist[r]+=1
            if stop<=z and not wires[z]:pending[z]=len(fans)
            fans.append([r,(1<<(z-11))if 11<=z<stop else 0]);wires[z]^=value
        elif op==80:
            q,j=next(it[5]),next(it[6])
            assert stop<=q<qc and j not in m and j<bc
            m[j]=wires[q];wires[q]=0;pending.pop(q,None)
        else:
            j=next(it[7]);assert j in m
            val=full
            if op==144:
                x=next(it[5]);safe(x);val=wires[x]
            elif op==160:
                x,y=next(it[3]),next(it[4]);safe(x);safe(y);assert x!=y
                val=wires[x]&wires[y]
            m[j]^=val
    assert all(next(t,None) is None for t in it)
    assert wires==init+requested+[0]*(qc-stop) and len(m)==meas and not any(m.values())
    assert sum(hist.values())==t
    # Count distinct odd-multiplicity destinations of each direct product.
    fans=[(r,y.bit_count())for r,y in fans]
    assert all(f<=b*J for r,f in fans)
    return dict(k=k,qubits=qc,hmr=meas,ccx=t,low=sel,rank_histogram=dict(hist),operations=ops,
        control_free_words=True,phase_zero=True,address_restored=True,workspace_clean=True,addresses=n,symbols=J*b,
        mixed_products_above_rank_two=sum(r>2 for r,f in fans),direct_fan_above_six=sum(f>6 for r,f in fans),
        above_rank_two_with_direct_word_fan=sum(r>2 and f>0 for r,f in fans),max_direct_fan=max(f for r,f in fans),
        sha256=hashlib.sha256(raw).hexdigest())
def audit(path):
    with zipfile.ZipFile(path) as z:
        prefix='dfthcsos/' if 'dfthcsos/submission.npz' in z.namelist()else ''
        data=np.load(io.BytesIO(z.read(prefix+'submission.npz')))
        b=int(data.get('brot',7));J=6 if b==8 else 5
        w=data['angle_words'];q=np.pad(w,((0,0),(0,(-w.shape[1])%J))).reshape(len(w),-1,J)
        assert len(z.infolist())==1+q.shape[1]
        rows=[]
        for k in range(q.shape[1]):
            d=q[:,k]^(q[:,k-1] if k else 0)
            rows.append(check(z.read(prefix+f'angle_k_{k}.kmb'),d,k,b))
        return dict(zip_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    totals={t:sum(row[t]for row in rows)for t in ('ccx','hmr','mixed_products_above_rank_two','direct_fan_above_six','above_rank_two_with_direct_word_fan','operations')},loaders=rows)
if __name__=='__main__':
    report=audit(sys.argv[1]);print(report['totals'],flush=True)
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
