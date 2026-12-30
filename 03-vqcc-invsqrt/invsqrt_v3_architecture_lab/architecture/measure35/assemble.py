"""Streaming Kickmix v2 assembly, with independent accounting of the final primitive records."""
import sys,json,hashlib,struct,math
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
arch=here.parent
sys.path.insert(0,str(arch/'chair/fusion36'))
from binary import encode
from audit_cost import count
out=here/'out'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(raw):
    assert raw[:8]==bytes.fromhex('d750c7d5c329d326')
    pos=104;parts=[]
    for i in range(12):
        t,n=struct.unpack_from('<QQ',raw,pos)
        assert i==t
        pos+=16
        parts.append(raw[pos:pos+n]);pos+=n
    assert pos==len(raw)
    return parts
def charges(g):
    amount=np.bincount(g[:,0],minlength=256)
    assert sum(int(amount[v])for v in [17,33,49])==len(g)
    return {int(i):int(q)for i,q in enumerate(amount)if q}
def compose(folder='out'):
    out=here/folder
    path=out/'wings.kmx'
    basic=read(out/'wings.json'); audit=count(path)
    assert audit['expected']==basic['expected'],(audit,basic)
    assert audit['phases']['arbitrary']==33
    lines=path.read_text().splitlines();header=lines[:23]
    sections=[]
    for a,b in [(23,basic['cut1']),(basic['cut1'],basic['cut2']),(basic['cut2'],len(lines))]:
        sections.append(decode(encode('\n'.join(header+lines[a:b]))))
    raw=encode('\n'.join(lines))
    assert decode(raw)==[sections[0][i] if i in (0,11) else b''.join(v[i] for v in sections)for i in range(12)]
    central=here/'out'/'pair.ops'
    tables=np.memmap(central,np.uint8,'r').reshape(-1,4)
    freq=charges(tables)
    sizes={1:len(tables),2:4*freq[49],3:4*freq[49],4:4*freq[49],
           5:4*freq[33],6:4*freq[33],7:4*freq[17]}
    cur=decode(raw)
    sz=[len(b)+2*sizes.get(i,0)for i,b in enumerate(cur)]
    widths=struct.unpack_from('<IIII',raw,16);assert widths[1]==35
    result=out/'paired35.kmb'
    def piece(g,i):
        if i==1:return g[:,0].tobytes()
        tag,coord=[(0,0),(0,0),(49,1),(49,2),(49,3),(33,1),(33,2),(17,1)][i]
        return g[g[:,0]==tag,coord].astype('<u4').tobytes()
    with result.open('wb')as f:
        f.write(raw[:32])
        f.write(struct.pack('<9Q',sz[1],*[sz[i]//4 for i in (2,5,7,8,9)],sz[10]//16,0,0))
        for i,b in enumerate(cur):
            f.write(struct.pack('<QQ',i,sz[i]))
            if i not in sizes:f.write(b);continue
            f.write(sections[0][i])
            for seq,j in [(tables,1),(tables[::-1],2)]:
                for lo in range(0,len(seq),1<<20):
                    f.write(piece(seq[lo:lo+(1<<20)],i))
                f.write(sections[j][i])
    assert result.stat().st_size==104+16*12+sum(sz)
    # Verify each op stream in its final location, including the reversed half.
    with result.open('rb') as f:
        f.seek(104)
        for i,b in enumerate(cur):
            assert struct.unpack('<QQ',f.read(16))==(i,sz[i])
            if i not in sizes:assert f.read(sz[i])==b;continue
            assert f.read(len(sections[0][i]))==sections[0][i]
            for seq,j in [(tables,1),(tables[::-1],2)]:
                for lo in range(0,len(seq),1<<20):
                    part=piece(seq[lo:lo+(1<<20)],i)
                    assert f.read(len(part))==part
                assert f.read(len(sections[j][i]))==sections[j][i]
        assert not f.read(1)
    margin=read(arch/'reciprocal/check5.json')['margin']
    rot=33/4*(.56*math.log2(2**64*33/(math.pi*margin))+5.3)
    price=audit['expected']+2*freq[49]+rot+audit['phases']['direct_t']/4
    data=dict(qubits=35,kmb_sha256=sha(result),pair_sha256=sha(central),bytes=result.stat().st_size,
              num_ops=sz[1],one_way_primitive_counts=freq,nonpair=audit,pair_round_trip=2*freq[49],
              expected_products=2*freq[49]+audit['expected'],rotation_cost=rot,margin=margin,phase_cost=rot+audit['phases']['direct_t']/4,
              expected_score=price*35,verified_serialization=True)
    (out/'cost.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
if __name__=='__main__':compose(*sys.argv[1:])

