"""Protocol adapter for the unmodified verifier's Python functions on Windows.

The packaged Kickmix is an ELF .so. This is a separate, exact, single-copy
bitset simulator only for this study's six KMB opcodes. No verifier file is
modified and no competition verification, salt or sampling API is invoked.
"""
from common import *
from dataclasses import dataclass
from types import ModuleType,SimpleNamespace
import struct
import kmb77
from synth import packed,unpacked
@dataclass(frozen=True)
class Wire:
    id:int
class FamilyMember:
    def __init__(self,path):
        self.path=Path(path)
        with open(path,'rb') as f:
            assert f.read(16)==kmb77.MAGIC
            ver,self.num_qubits,self.nb,nregs,nop,*sz=struct.unpack('<4I9Q',f.read(88))
            assert ver==2 and 0<self.num_qubits<=128
            self.register_data={}
            for _ in range(nregs):
                tag,size=struct.unpack('<QQ',f.read(16));assert tag==0
                data=f.read(size);l,n=struct.unpack_from('<II',data)
                name=data[8:8+l].decode()
                numbers=struct.unpack_from('<'+'I'*n,data,8+l)
                assert all(k&(1<<31) for k in numbers)
                assert name not in self.register_data
                self.register_data[name]=tuple(Wire(k&0x7fffffff) for k in numbers)
            assert struct.unpack('<QQ',f.read(16))==(1,nop)
            self.codes=frozenset(f.read(nop))
            assert self.codes<=set([17,33,49,80,144,160])
        self.J=nregs-1
    def __str__(self):
        # The rotation scan only requires the actual set of gate names.
        return '\n'.join(kmb77.INV[c] for c in sorted(self.codes))
class ExactSimulator:
    def __init__(self,*,batch_size,debug_print,seed,counting_operations):
        assert counting_operations and 0<batch_size<=2048
        self.n=batch_size;self.full=(1<<self.n)-1
        self.cnt=0;self.clear_for_shot()
    def use_same_registers_as(self,c):
        assert c.num_qubits<=128
    def clear_for_shot(self):
        self.s=[0]*128;self.res=0
    def write_across_shots(self,reg,values):
        for r,v in zip(reg,values,strict=True):self.s[r.id]=packed(v)
    def read_across_shots(self,reg):
        return np.stack([unpacked(self.s[r.id],self.n) for r in reg]).astype(bool)
    def read_phase_flipped_across_shots(self):
        return unpacked(self.res,self.n).astype(bool)
    def operation_statistics(self):return SimpleNamespace(num_toffoli_like=self.cnt*self.n)
    def do(self,c):
        nq,nb,ops=kmb77.decode_kmb(c.path.read_bytes(),11,7,c.J)
        assert nq==c.num_qubits and nb==c.nb
        s=self.s;phase=[];mask=self.full
        for op in ops:
            name=op[0]
            if name=='CX':s[op[2]]^=s[op[1]]
            elif name=='CCX':s[op[3]]^=s[op[1]]&s[op[2]];self.cnt+=1
            elif name=='X':s[op[1]]^=mask
            elif name=='HMR':
                assert op[2]==len(phase) and 11+7*c.J<=op[1]<nq
                phase.append(s[op[1]]);s[op[1]]=0
            elif name=='CZ':phase[op[3]]^=s[op[1]]&s[op[2]]
            elif name=='Z':phase[op[2]]^=s[op[1]]
            else:raise ValueError(op)
        assert len(phase)==nb
        for t in phase:self.res|=t
def verifier_modules():
    import importlib
    # Satisfy the verifier's missing binary import only inside this process.
    adapter=ModuleType('kickmix')
    adapter.q=Wire;adapter.array=tuple;adapter.Circuit=FamilyMember
    adapter.Simulator=ExactSimulator
    assert 'kickmix' not in sys.modules
    sys.modules['kickmix']=adapter
    try:
        cir=importlib.import_module('dfthcsos.scoreinfra.circuits')
        ver=importlib.import_module('dfthcsos.verify')
    finally:
        del sys.modules['kickmix']
    assert Path(cir.__file__).resolve()==OFFICIAL/'scoreinfra/circuits.py'
    assert Path(ver.__file__).resolve()==OFFICIAL/'verify.py'
    return cir,ver
