# SPDX-License-Identifier: Apache-2.0
"""Independent packet audit for the two final ZIPs.
Adapted from #42 readback, without imports from training or synthesis."""
from pathlib import Path
import numpy as np
from collections import Counter
import struct,hashlib,zipfile,io,json,sys
def sha(x):return hashlib.sha256(x).hexdigest()
def pack(x):return int.from_bytes(np.packbits(x,bitorder='little'),'little')
def columns(w):return [pack((w[:,j]>>b)&1) for j in range(6) for b in range(7)]
def read(raw):
    assert raw[:16].hex()=='d750c7d5c329d326e3cc9f6834f2b8bf'
    version,qc,bc,nreg,ops,t,u,v,meas,nphase,a0,a1,a2=struct.unpack_from('<4I9Q',raw,16)
    assert version==2 and 53<=qc<=128 and nreg==7 and not (a0|a1|a2)
    cursor=104
    def pop(expected):
        nonlocal cursor
        kind,size=struct.unpack_from('<QQ',raw,cursor);cursor+=16
        assert kind==expected and cursor+size<=len(raw)
        cursor+=size
        return raw[cursor-size:cursor]
    for i in range(-1,6):
        p=pop(0);ln,cnt=struct.unpack_from('<II',p)
        name='selection' if i<0 else 'word_'+str(i)
        assert len(p)==8+ln+4*cnt and p[8:8+ln].decode()==name
        start=0 if i<0 else 11+7*i;num=11 if i<0 else 7
        assert cnt==num and list(struct.unpack_from('<%dI'%cnt,p,8+ln))==[0x80000000+i for i in range(start,start+num)]
    code=pop(1);assert len(code)==ops
    S=[memoryview(pop(j)).cast('I')for j in range(2,10)]
    assert list(map(len,S))==[t,t,t,u,u,v,meas,nphase]
    assert not pop(10) and pop(11)==bytes(8) and cursor==len(raw)
    assert all(max(v,default=-1)<qc for v in S[:6])
    assert max(S[6],default=-1)<bc and max(S[7],default=-1)<bc
    assert set(code)<=set([17,33,49,80,128,144,160])
    return qc,code,S
def check(parsed,n,left,right,arbitrary=False,require=True):
    qc,code,S=parsed
    it=[iter(x)for x in S];m={}
    full=(1<<n)-1
    init=[pack((np.arange(n)>>i)&1)for i in range(11)]
    if arbitrary:
        goal=[(1<<(n+i))^a^b for i,(a,b) in enumerate(zip(left,right))]
        left=[1<<(n+i) for i in range(42)]
    else:goal=right
    wires=init+left+[0]*(qc-53)
    ctrl=0
    for op in code:
        if op==17:
            wires[next(it[5])]^=full
        elif op==33:
            x,y=next(it[3]),next(it[4]);assert x!=y
            ctrl+=int(11<=x<53)
            wires[y]^=wires[x]
        elif op==49:
            x,y,z=next(it[0]),next(it[1]),next(it[2])
            assert x!=y and x!=z and y!=z
            ctrl+=int(11<=x<53)+int(11<=y<53)
            wires[z]^=wires[x]&wires[y]
        elif op==80:
            q,j=next(it[5]),next(it[6])
            assert 53<=q<qc and j not in m
            m[j]=wires[q];wires[q]=0
        else:
            j=next(it[7]);assert j in m
            val=full
            if op==144:
                x=next(it[5]);ctrl+=int(11<=x<53);val=wires[x]
            elif op==160:
                x,y=next(it[3]),next(it[4]);assert x!=y
                ctrl+=int(11<=x<53)+int(11<=y<53)
                val=wires[x]&wires[y]
            m[j]^=val
    assert all(next(t,None) is None for t in it)
    if arbitrary:assert not ctrl
    deviations=[a^b for a,b in zip(wires,init+goal+[0]*(qc-53))]
    if require:assert not any(deviations) and not any(m.values())
    diff=0
    for x in deviations:diff|=x
    return dict(word_control_occurrences=ctrl,hmr=len(m),ccx=len(S[0]),width=qc,operations=len(code),
        mismatched_addresses=int(diff.bit_count()),nonzero_phase_coefficients=sum(x!=0 for x in m.values()))
def audit(p,strict):
    rows=[]
    with zipfile.ZipFile(p) as z:
        assert len(z.infolist())==14 and z.testzip()==None
        data=np.load(io.BytesIO(z.read('submission.npz')),allow_pickle=False)
        b=int(data['brot']);w=data['angle_words'];n=len(w)
        assert w.shape==(1727,75) and w.min()>=0 and w.max()<128 and b==7 and data['W'].shape==(13,127,32)
        q=np.pad(w,((0,0),(0,3))).reshape(n,13,6)
        for k in range(13):
            raw=z.read(f'angle_k_{k}.kmb')
            parsed=read(raw)
            left=columns(q[:,k-1]) if k else [0]*42
            right=columns(q[:,k])
            f=check(parsed,n,left,right)
            assert check(parsed,n,right,left)==f
            if strict:assert check(parsed,n,left,right,True)==f
            rec=dict(k=k,sha256=sha(raw),forward=True,reverse=True,arbitrary_proved=strict,**f)
            if not strict and k:
                outside=check(parsed,n,[0]*42,[a^b for a,b in zip(left,right)],require=False)
                rec['zero_input_xor_mismatches']=outside['mismatched_addresses']
                rec['zero_input_nonzero_phase_coefficients']=outside['nonzero_phase_coefficients']
            rows.append(rec)
        totals={k:sum(r[k] for r in rows) for k in ['word_control_occurrences','hmr','ccx','operations','nonzero_phase_coefficients','mismatched_addresses']}
        totals['max_width']=max(r['width']for r in rows)
        return dict(archive_sha256=sha(Path(p).read_bytes()),factor_sha256=sha(z.read('submission.npz')),addresses=n,
                    incoming_symbols=42 if strict else 0,totals=totals,loaders=rows)
if __name__=='__main__':
    for p in sys.argv[1:]:
        r=audit(p,Path(p).stem=='full32')
        print(p,r['totals'],flush=True)
        Path(p).with_suffix('.packets.json').write_text(json.dumps(r,indent=2))
