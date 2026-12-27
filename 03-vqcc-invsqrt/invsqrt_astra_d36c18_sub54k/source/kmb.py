# SPDX-License-Identifier: Apache-2.0
"""Write the Kickmix version 2 packets used by this generator.

Field layout checked against the public Qualtran format and Barlow's
qhdl_kmb reader. Input consists exclusively of freshly emitted KMX lines.
"""
from fractions import Fraction
from struct import pack
import json
MAGIC=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')
OP={'NEG':0,'PUSH_CONDITION':1,'POP_CONDITION':1,'INFO_TAG':6,
    'X':17,'Z':16,'Z_POW':19,'CX':33,'CZ':32,'CCX':49,'CSWAP':50,'HMR':80}

def packet(kind,body):
    return pack('<QQ',kind,len(body))+body

def encode(lines):
    assert lines[:22]==[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]
    assert lines[22]=='REGISTER r0 "x"'
    streams=[bytearray() for _ in range(12)]
    nqubits=nbits=0
    ends=[]
    text=bytearray()
    for line in lines[23:]:
        tok=line.split()
        name=tok[0]
        code=OP[name]
        if name=='INFO_TAG':
            text.extend(json.loads(line.partition(' ')[2]).encode())
            ends.append(len(text))
        if 'if' in tok:
            assert tok[-2]=='if'
            code|=128
            streams[9]+=pack('<I',int(tok[-1][1:]))
            tok=tok[:-2]
        streams[1].append(code)
        width=(code>>4)&3
        for offset in range(width):
            arg=tok[1+offset]
            assert arg.startswith('q')
            wire=int(arg[1:])
            nqubits=max(nqubits,wire+1)
            streams[{1:7,2:5,3:2}[width]+offset]+=pack('<I',wire)
        if name=='HMR':
            b=int(tok[2][1:])
            streams[8]+=pack('<I',b)
            nbits=max(nbits,b+1)
        elif name=='Z_POW':
            theta=Fraction(tok[2])*(1<<127)
            assert theta.denominator==1
            streams[10]+=(int(theta)%(1<<128)).to_bytes(16,'little')
    assert nqubits==36
    streams[0]=pack('<II',1,22)+b'x'+pack('<22I',*(2**31+i for i in range(22)))
    streams[11]=pack('<Q',len(ends))+b''.join(pack('<Q',i) for i in ends)+text
    header=pack('<4I9Q',2,nqubits,nbits,1,len(streams[1]),
        *(len(streams[i])//4 for i in [2,5,7,8,9]),len(streams[10])//16,len(ends),len(text))
    return MAGIC+header+b''.join(packet(i,s) for i,s in enumerate(streams))
