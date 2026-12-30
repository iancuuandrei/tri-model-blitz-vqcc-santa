# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Portable writer for the emitted subset of Qualtran Kickmix v2.
Register x only, no tags, exactly dyadic angles. No binary inputs.
"""
from pathlib import Path
from fractions import Fraction
from struct import pack
import hashlib,sys,json
ROOT=Path(__file__).resolve().parent
TYPES=dict(NEG=0,POP_CONDITION=1,Z=16,X=17,Z_POW=19,CZ=32,CX=33,SWAP=34,CCX=49,
           CCZ=48,CSWAP=50,HMR=80,PUSH_CONDITION=129,BIT_STORE0=64,BIT_INVERT=66)
def packet(tag,b):
    return pack('<QQ',tag,len(b))+b

def encode(text):
    streams=[bytearray() for _ in range(12)]
    streams[11].extend(pack("<Q",0))
    nqubits=nbits=0
    lines=text.splitlines()
    assert lines[:23]==[f'APPEND_TO_REGISTER q{j} r0' for j in range(22)]+['REGISTER r0 "x"']
    streams[0].extend(pack('<IIc22I',1,22,b'x',*(0x80000000+i for i in range(22))))
    for line in lines[23:]:
        op,*fields=line.split()
        kind=TYPES[op]
        if 'if' in fields:
            assert fields[-2]=='if'
            cb=int(fields[-1][1:])
            fields=fields[:-2]
            kind|=0x80
            streams[9].extend(pack('<I',cb))
            nbits=max(nbits,cb+1)
        n=kind>>4&3
        streams[1].append(kind)
        for j in range(n):
            assert fields[j].startswith('q')
            q=int(fields[j][1:])
            nqubits=max(nqubits,q+1)
            streams[[0,7,5,2][n]+j].extend(pack('<I',q))
        if kind&64:
            assert fields[n].startswith('b')
            b=int(fields[n][1:]);nbits=max(nbits,b+1)
            streams[8].extend(pack('<I',b))
        if op=='Z_POW':
            # A half turn is 2**127 units in the full-turn angle stream.
            u=Fraction(fields[n])*(1<<127)
            assert u.denominator==1
            streams[10].extend((int(u)%(1<<128)).to_bytes(16,'little'))
        assert len(fields)==n+int(bool(kind&64))+int(op=='Z_POW')
    counts=[len(streams[1])]+[len(streams[i])//4 for i in (2,5,7,8,9)]+[len(streams[10])//16,0,0]
    head=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')+pack('<4I9Q',2,nqubits,nbits,1,*counts)
    return head+b''.join(packet(t,w) for t,w in enumerate(streams))
def write(folder):
    folder=(ROOT/folder).resolve()
    assert folder.is_relative_to(ROOT)
    data=encode((folder/'invsqrt.kmx').read_text())
    out=folder/'invsqrt.kmb'
    if out.exists():
        orig=out.read_bytes()
        if orig!=data:
            pos=next((i for i,(a,b) in enumerate(zip(orig,data)) if a!=b),min(len(orig),len(data)))
            raise ValueError((len(orig),len(data),pos,orig[pos:pos+24].hex(),data[pos:pos+24].hex()))
    else:out.write_bytes(data)
    digest=hashlib.sha256(data).hexdigest()
    d=json.loads((folder/'build.json').read_text())
    d.update(kmb_sha256=digest,Q=d['peak'])
    (folder/'build.json').write_text(json.dumps(d,indent=2)+'\n')
    print(folder.name,len(data),digest,flush=True)
if __name__=='__main__':
    for f in sys.argv[1:]:write(f)
