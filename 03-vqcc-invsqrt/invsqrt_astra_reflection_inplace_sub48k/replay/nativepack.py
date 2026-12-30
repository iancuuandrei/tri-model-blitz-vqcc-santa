# SPDX-License-Identifier: Apache-2.0
"""Streaming adaptation of the local Apache-2.0 q33_pebble Kickmix v2 encoder."""
from pathlib import Path
from fractions import Fraction
from struct import pack
import hashlib,sys,json
OPS={'NEG':0,'POP_CONDITION':1,'PUSH_CONDITION':1,'Z':16,'X':17,'Z_POW':19,
     'HMR':80,'CZ':32,'CX':33,'CCX':49,'CSWAP':50}
def encode(path):
    data=[bytearray() for _ in range(12)]
    data[0]+=pack('<2I',1,22)+b'x'+pack('<22I',*(2**31+i for i in range(22)))
    data[11]+=pack('<Q',0)
    nq=22;nb=0
    with Path(path).open('r',encoding='ascii') as stream:
        assert stream.readline().strip()=='REGISTER r0 "x"'
        for i in range(22):assert stream.readline().strip()==f'APPEND_TO_REGISTER q{i} r0'
        for line in stream:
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
def save(stem):
    src=Path(stem+'.kmx')
    b=encode(src)
    out=src.with_suffix('.kmb')
    if out.exists():assert out.read_bytes()==b,'binary mismatch '+stem
    else:out.write_bytes(b)
    print(stem,len(b),hashlib.sha256(b).hexdigest(),flush=True)
if __name__=='__main__':
    for stem in sys.argv[1:]:save(stem)
