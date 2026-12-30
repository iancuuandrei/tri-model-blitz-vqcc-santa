"""Write a complete KickMix v2 circuit with a bounded working set."""
from data import *
from lead_pair import measured
from anchor import Direct
from joint_check import join
from shell_gate import exterior,C
import struct
from binary import encode
from audit_cost import count
from replay_pairs import ledger

def split(blob):
    magic=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')
    assert blob[:16]==magic
    v,q,b,n=struct.unpack_from('<4I',blob,16)
    assert v==2 and q<=36 and n==1
    at=104
    out=[]
    for i in range(12):
        t,l=struct.unpack_from('<QQ',blob,at);at+=16
        assert t==i
        out.append(blob[at:at+l]);at+=l
    assert at==len(blob)
    return b,out

def shell():
    c,norm,back,ext=exterior(2,2,True,True)
    base=Direct()
    fw,rev=measured(True,False),measured(True,True)
    before=norm+base.prefix+list(join(fw.ops,c.nbits))
    after=list(join(rev.ops,c.nbits+fw.nbits))+base.prefix[::-1]+back
    middle=base.routing+c.ops+base.routing[::-1]
    c.nbits+=fw.nbits+rev.nbits
    # Delimit generator sections only. No marker reaches the KMB.
    marker=[('ZP',35,1,None)]
    c.ops=before+marker+middle+marker+after
    lines=C.K.kmx_text(c,list(range(22))).splitlines()
    marks=[i for i,l in enumerate(lines) if l.startswith('Z_POW q35 ')]
    assert len(marks)==2
    parts=[];nbits=0
    for start,end in ((23,marks[0]),(marks[0]+1,marks[1]),(marks[1]+1,len(lines))):
        text='\n'.join(lines[:23]+[l for l in lines[start:end] if not(l.startswith('Z_POW ') and l.endswith(' 0.0'))])+'\n'
        k,streams=split(encode(text));nbits=max(nbits,k)
        if parts:streams[0]=streams[11]=b''
        parts.append(streams)
    text='\n'.join(l for i,l in enumerate(lines) if i not in marks and not(l.startswith('Z_POW ') and l.endswith(' 0.0')))+'\n'
    path=HERE/'surrounding.kmx'
    path.write_text(text,encoding='ascii',newline='\n')
    audit=count(path)
    assert audit['expected']==ext['cost']+fw.toffolis_exp()+rev.toffolis_exp()
    assert audit['phases']['arbitrary']==33 and audit['phases']['direct_t']==1
    return parts,nbits,audit

def chunks(j,rev):
    path=HERE/f'pair{j:02}.ops'
    assert path.stat().st_size%4==0
    n=path.stat().st_size//4
    with path.open('rb') as f:
        for i in range(0,n,262144):
            size=min(n-i,262144)
            if rev:f.seek((n-i-size)*4)
            m=np.fromfile(f,'u1',size*4).reshape(-1,4)
            if rev:
                m=m[::-1].copy()
                k=m[:,0]
                k[k>=5]=11-k[k>=5]
            yield m

def stream(m,bit):
    k,a,b,c=m.T
    assert k.min()>=1 and k.max()<=6 and max(a.max(),b.max(),c.max())<36
    erase=k==6
    pos=np.arange(len(m),dtype=np.int32)+np.cumsum(erase,dtype=np.int32)
    nz=int(pos[-1])+1
    codes=np.empty(nz,np.uint8)
    codes[pos]=np.array([0,17,33,49,50,49,160],np.uint8)[k]
    codes[pos[erase]-1]=80
    one=(k==1)|erase;two=(k==2)|erase;three=(k>=3)&(k<=5)
    def u(x):return x.astype('<u4').tobytes()
    bits= np.arange(bit,bit+int(erase.sum()),dtype='<u4')
    return [b'',codes.tobytes(),u(a[three]),u(b[three]),u(c[three]),u(a[two]),u(b[two]),
         u(np.where(erase,c,a)[one]),bits.tobytes(),bits.tobytes(),b'',b''],bit+len(bits)

def lengths(j):
    k=np.zeros(7,np.int64)
    for m in chunks(j,False):k+=np.bincount(m[:,0],minlength=7)
    assert k[5]==k[6] and not k[0]
    one=int(k[1]+k[6]);two=int(k[2]+k[6]);three=int(k[3]+k[4]+k[5])
    return [0,one+two+three,4*three,4*three,4*three,4*two,4*two,4*one,4*int(k[6]),4*int(k[6]),0,0]

def emit():
    parts,bit,audit=shell()
    nums=ledger()
    ids=list(range(13,0,-2));lens={j:lengths(j) for j in ids}
    for j in ids:assert lens[j][2]//4==nums['pair',j]['forward']
    n=[sum(len(x[i]) for x in parts)+2*sum(l[i] for l in lens.values()) for i in range(12)]
    high=bit+2*sum(l[8]//4 for l in lens.values())
    counts=[n[1]]+[n[i]//4 for i in (2,5,7,8,9)]+[n[10]//16,0,0]
    raw=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')+struct.pack('<4I9Q',2,36,high,1,*counts)
    path=HERE/'invsqrt.kmb'
    section=[]
    with path.open('w+b') as f:
        f.write(raw)
        offsets=[]
        for i,z in enumerate(n):
            f.write(struct.pack('<QQ',i,z))
            offsets.append(f.tell());f.seek(z,1)
        f.truncate()
        def write(buf):
            for i,data in enumerate(buf):
                if not data:continue
                f.seek(offsets[i]);f.write(data);offsets[i]+=len(data)
        start=offsets[:]
        for tag in [0,*ids,100,*[-j for j in ids[::-1]],200]:
            before=offsets[:]
            if tag in (0,100,200):
                write(parts[tag//100])
            else:
                for m in chunks(abs(tag),tag<0):
                    buf,bit=stream(m,bit);write(buf)
            delta=[a-b for a,b in zip(offsets,before)]
            if 0<abs(tag)<100:assert delta==lens[abs(tag)]
            section.append(dict(tag=tag,lengths=delta))
        assert bit==high and offsets==[a+b for a,b in zip(start,n)]
    price=audit['expected']+2*sum(l[2]//4 for l in lens.values())
    score=read(HERE/'cost.json')
    assert price==score['equivalents']
    data=dict(sha256=sha(path),bytes=path.stat().st_size,ops=n[1],q=36,bits=bit,product_equivalents=price,
              phase=score['phase'],score=score['score'],surrounding_audit=audit,sections=section)
    save('circuit.json',data)
    print({k:v for k,v in data.items() if not isinstance(v,(list,dict))},flush=True)
if __name__=='__main__':emit()
