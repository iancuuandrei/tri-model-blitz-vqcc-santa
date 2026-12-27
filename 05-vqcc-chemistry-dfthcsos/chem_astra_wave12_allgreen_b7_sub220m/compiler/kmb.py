# SPDX-License-Identifier: Apache-2.0
# Wave 11. Generalize #42 to variable word count, bit width, and high domain.
"""Small, strict binary v2 reader/writer for this compiler's instruction subset.
Packet layout follows the public Kickmix v2 file format. No native bindings required."""
import struct
from types import SimpleNamespace
from pathlib import Path
from array import array
import sys
assert sys.byteorder=='little' and array('I').itemsize==4
MAGIC=bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')
OP={'X':17,'CX':33,'CCX':49,'HMR':80,'Z':144,'CZ':160,'NEG':128}
INV={v:k for k,v in OP.items()}
def registers(ns,b,J):
    return {'selection':list(range(ns)),**{f'word_{k}':list(range(ns+b*k,ns+b*(k+1))) for k in range(J)}}
def packet(kind,data):
    return struct.pack('<QQ',kind,len(data))+data
def encode(lines,ns,b,J):
    REG=registers(ns,b,J)
    streams=[array('I')for _ in range(8)]
    codes=bytearray()
    for line in lines:
        if not line:continue
        op,*tokens=line.split()
        c=OP[op];codes.append(c)
        n=(c>>4)&3
        start={3:0,2:3,1:5,0:6}[n]
        for j in range(n):
            assert tokens[j].startswith('q')
            streams[start+j].append(int(tokens[j][1:]))
        if c&128:
            assert tokens[n]=='if' and tokens[n+1][0]=='b'
            streams[7].append(int(tokens[n+1][1:]))
        elif c&64:
            assert tokens[n][0]=='b'
            streams[6].append(int(tokens[n][1:]))
        assert len(tokens)==n+int(bool(c&64))+2*int(bool(c&128))
    nq=max(ns+J*b-1,*[max(t,default=-1) for t in streams[:6]])+1
    nb=max([-1,*streams[6],*streams[7]])+1
    shape=[len(streams[i]) for i in [0,3,5,6,7]]
    out=bytearray(MAGIC+struct.pack('<4I9Q',2,nq,nb,len(REG),len(codes),*shape,0,0,0))
    for name,q in REG.items():
        out+=packet(0,struct.pack('<II',len(name),len(q))+name.encode()+array('I',(i|0x80000000 for i in q)).tobytes())
    out+=packet(1,codes)
    for i,t in enumerate(streams):out+=packet(2+i,t.tobytes())
    out+=packet(10,b'')+packet(11,bytes(8))
    return out
class Circuit:
    @classmethod
    def from_file(cls,path,ns,bits,J,format='kmb'):
        REG=registers(ns,bits,J)
        assert format=='kmb'
        f=memoryview(Path(path).read_bytes())
        assert bytes(f[:16])==MAGIC
        version,nq,nb,nreg,nop,n3,n2,n1,nbit,ncond,na,nt,nchar=struct.unpack_from('<4I9Q',f,16)
        assert version==2 and na==nt==nchar==0 and nreg==J+1 and ns+J*bits<=nq<=128
        pos=104
        def read(id):
            nonlocal pos
            kind,n=struct.unpack_from('<QQ',f,pos)
            assert kind==id and pos+16+n<=len(f)
            pos+=16+n
            return f[pos-n:pos]
        c=cls();c.register_data={};c.num_qubits=nq;c.num_bits=nb
        for expected,q in REG.items():
            b=read(0);ln,n=struct.unpack_from('<II',b)
            name=bytes(b[8:8+ln]).decode()
            assert name==expected and n==len(q)
            ids=list(b[8+ln:].cast('I'))
            assert ids==[i|0x80000000 for i in q]
            c.register_data[name]=[SimpleNamespace(id=i) for i in q]
        codes=read(1);assert len(codes)==nop
        s=[read(i).cast('I') for i in range(2,10)]
        assert list(map(len,s))==[n3,n3,n3,n2,n2,n1,nbit,ncond]
        assert len(read(10))==0 and bytes(read(11))==bytes(8) and pos==len(f)
        assert all(max(v,default=-1)<nq for v in s[:6])
        assert all(max(v,default=-1)<nb for v in s[6:])
        it=[iter(x) for x in s]
        def line(op):
            n=(op>>4)&3
            j=(6,5,3,0)[n]
            t=[INV[op]]+[f'q{next(it[r])}'for r in range(j,j+n)]
            if op&64:t.append(f'b{next(it[6])}')
            if op&128:t.extend(('if',f'b{next(it[7])}'))
            return ' '.join(t)
        c.lines=[line(x) for x in codes]
        assert all(next(t,None)==None for t in it)
        c.count=bytes(codes).count(49)
        return c
    def operation_statistics(self):return SimpleNamespace(num_toffoli_like=self.count)
    def __len__(self):return len(self.lines)
    def __str__(self):return '\n'.join(self.lines)
