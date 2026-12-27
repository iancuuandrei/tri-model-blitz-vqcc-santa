# SPDX-License-Identifier: Apache-2.0
"""Independent pure-Python Kickmix v2 encoder for the emitted KMX subset."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from struct import pack
import hashlib,sys,json

OPS={'NEG':0,'POP_CONDITION':1,'PUSH_CONDITION':1,'Z':16,'X':17,'Z_POW':19,
     'HMR':80,'CZ':32,'CX':33,'SWAP':34,'CCZ':48,'CCX':49,'CSWAP':50}

def binary(text):
    lines=text.splitlines()
    assert lines[:23]==[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]+['REGISTER r0 "x"']
    data=[bytearray() for _ in range(12)]
    data[0]+=pack('<2I',1,22)+b'x'+pack('<22I',*(2**31+i for i in range(22)))
    data[11]+=pack('<Q',0)
    nq=22;nb=0
    for line in lines[23:]:
        op,*args=line.split()
        cmd=OPS[op]
        if 'if' in args:
            assert args[-2]=='if'
            cmd|=128
            c=int(args[-1][1:])
            data[9]+=pack('<I',c)
            nb=max(nb,c+1)
            args=args[:-2]
        data[1].append(cmd)
        if op=='Z_POW':
            # Textual angles are half-turns. Keep every dyadic bit exact.
            units=Fraction(args.pop())*(1<<127)
            assert units.denominator==1
            data[10]+=(int(units)%(1<<128)).to_bytes(16,'little')
        if op=='HMR':
            c=int(args.pop()[1:])
            data[8]+=pack('<I',c)
            nb=max(nb,c+1)
        n=len(args)
        assert n==((cmd>>4)&3)
        for j,q in enumerate(args):
            assert q[0]=='q'
            i=int(q[1:])
            data[{3:2,2:5,1:7}[n]+j]+=pack('<I',i)
            nq=max(nq,i+1)
    h=pack('<16s4I9Q',bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf'),2,nq,nb,1,len(data[1]),
           *(len(data[k])//4 for k in (2,5,7,8,9)),len(data[10])//16,0,0)
    return h+b''.join(pack('<QQ',i,len(chunk))+chunk for i,chunk in enumerate(data))

def save(folder):
    f=folder/'invsqrt.kmb'
    kmx=folder/'invsqrt.kmx'
    b=binary(kmx.read_text())
    if f.exists() and b!=f.read_bytes():
        ref=f.read_bytes()
        raise ValueError(('encoder mismatch',len(b),len(ref),next((i for i,(l,r) in enumerate(zip(b,ref)) if l!=r),None)))
    if not f.exists():f.write_bytes(b)
    report=folder/'build.json'
    r=json.loads(report.read_text())
    assert r['kmx_sha256']==hashlib.sha256(kmx.read_bytes()).hexdigest()
    r.update(Q=r['peak'],kmb_sha256=hashlib.sha256(b).hexdigest())
    report.write_text(json.dumps(r,indent=2)+'\n')
    print(folder,r['kmb_sha256'],flush=True)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    for name in sys.argv[1:]:
        folder=(root/name).resolve()
        assert folder.is_relative_to(root)
        save(folder)

