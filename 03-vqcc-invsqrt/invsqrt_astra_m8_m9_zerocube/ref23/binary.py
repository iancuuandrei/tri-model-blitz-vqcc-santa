# SPDX-License-Identifier: Apache-2.0
"""Serialize the generator's instruction subset to Kickmix binary v2.
Layout references: Qualtran Kickmix and James Barlow's qhdl_kmb.py (Apache-2.0).
"""
from fractions import Fraction
from struct import pack
from collections import defaultdict

MAGIC=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')
OP={'NEG':0,'POP_CONDITION':1,'PUSH_CONDITION':1,'Z':16,'X':17,'Z_POW':19,
    'CZ':32,'CX':33,'SWAP':34,'CCZ':48,'CCX':49,'CSWAP':50,'HMR':80}

def encode(lines):
    assert lines[:23]==[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]+['REGISTER r0 "x"']
    ops=bytearray()
    groups=[[],[],[]]
    bs=[];conds=[];angles=bytearray()
    qmax=21
    for line in lines[23:]:
        kind,*args=line.split()
        op=OP[kind]
        if len(args)>=2 and args[-2]=='if':
            assert args[-1][0]=='b'
            conds.append(int(args[-1][1:]))
            args=args[:-2];op|=128
        if kind=='HMR':
            b=args.pop()
            assert b[0]=='b'
            bs.append(int(b[1:]))
        if kind=='Z_POW':
            ang=Fraction(args.pop())*(1<<63)
            assert ang.denominator==1
            angles+=pack('<QQ',0,int(ang)%(1<<64))
        q=tuple(int(s[1:]) for s in args)
        assert all(s[0]=='q' for s in args) and len(q)==(op>>4&3)
        if q:
            groups[len(q)-1].append(q)
            qmax=max(qmax,*q)
        ops.append(op)
    assert len(set(bs))==len(bs) and set(conds)<=set(bs)
    one,two,three=groups
    out=bytearray(MAGIC)
    out+=pack('<4I9Q',2,qmax+1,max(bs)+1,1,len(ops),len(three),len(two),len(one),len(bs),len(conds),len(angles)//16,0,0)
    def packet(index,buf):
        out.extend(pack('<QQ',index,len(buf)));out.extend(buf)
    packet(0,pack('<IIc22I',1,22,b'x',*(0x80000000+i for i in range(22))))
    packet(1,ops)
    for i,stream in enumerate([*zip(*three),*zip(*two),*zip(*one),bs,conds]):
        packet(2+i,pack('<'+str(len(stream))+'I',*stream))
    packet(10,angles)
    packet(11,pack('<Q',0))
    return bytes(out)
