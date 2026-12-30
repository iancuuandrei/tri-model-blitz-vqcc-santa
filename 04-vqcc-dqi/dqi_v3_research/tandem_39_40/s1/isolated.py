# SPDX-License-Identifier: Apache-2.0
"""Isolated bit-sliced arithmetic harness for R40. No Kickmix binary or compiler.
Reuses only the arithmetic definitions in the pinned #76 Apache-2.0 source.
"""
import ast, functools, hashlib, random, sys, types, zipfile
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and Path.cwd().name=='s1'
root=Path('../../source76').resolve()
archive=root/'vendor/dqi_source.zip'
sha=lambda x: hashlib.sha256(x).hexdigest()
digests={'vendor/dqi_source.zip':sha(archive.read_bytes())}
assert digests['vendor/dqi_source.zip']=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
srczip=zipfile.ZipFile(archive)
def module(name,**d):
    mod=types.ModuleType(name)
    mod.__dict__.update(d)
    sys.modules[name]=mod
    return mod
def raw(name):
    file=root/(name+'.py')
    if file.exists():
        key=name+'.py'
        data=file.read_bytes()
    else:
        key,=[p for p in srczip.namelist() if p.endswith('/'+name+'.py')]
        data=srczip.read(key)
    digests[key]=sha(data)
    return data.decode('utf-8-sig')
def defs(name,selected=None,*,assign=False,alias=None,**env):
    m=module(alias or name,cache=functools.cache,km=km,**env)
    tree=ast.parse(raw(name))
    def take(node):
        if isinstance(node,ast.FunctionDef):
            return selected is None or node.name in selected.split()
        return assign and isinstance(node,ast.Assign)
    tree.body=[node for node in tree.body if take(node)]
    exec(compile(tree,name+'.py','exec'),m.__dict__)
    return m

class GF:
    def __init__(self,n):
        self.degree=n
        self.modulus={2:7,3:11,4:19,6:67,12:0x1053}[n]
        self.primitive_element=2
    def mul(self,x,y):
        a,b,v=int(x),int(y),0
        while b:
            if b&1:v^=a
            a<<=1;b>>=1
            if a>>self.degree:a^=self.modulus
        return v
    def pow(self,x,n):
        v=1
        while n:
            if n&1:v=self.mul(v,x)
            n>>=1;x=self.mul(x,x)
        return v
    def invert(self,a):
        assert a
        return self.pow(a,(1<<self.degree)-2)
    def square(self,a):return self.mul(a,a)
F=GF(12)
class Bit:
    def __init__(self):self.v=0
class Q(Bit):pass
class C(Bit):pass

def parts(*words):
    arrays=[w if isinstance(w,(tuple,list)) else [w] for w in words]
    n=max(map(len,arrays))
    assert all(len(w) in (1,n) for w in arrays)
    return zip(*(w if len(w)==n else w*n for w in arrays),strict=True)
class Gates:
    """Masks are independent seeded lanes. Only fully quantum CCZ/CCX count."""
    def __init__(self,shots,seed):
        self.N=shots
        self.full=(1<<shots)-1
        self.rng=random.Random(seed)
        self.live=set(); self.classical=set()
        self.num_allocated_qubits=self.peak=self.T=self.hmr_count=self.phase=0
        self.cnt={'cx':0,'ccx':0,'ccz':0,'cz':0,'init_and':0,'del_and':0}
    def alloc_qubits(self,n):
        q=[Q() for i in range(n)]
        self.live.update(q)
        self.num_allocated_qubits+=n
        self.peak=max(self.peak,self.num_allocated_qubits)
        return q
    def alloc_bits(self,n):
        c=[C() for i in range(n)];self.classical.update(c)
        return c
    def free(self,w):
        for v in w:
            if isinstance(v,Q):
                assert v.v==0,'nonzero qubit released'
                self.live.remove(v);self.num_allocated_qubits-=1
            else:self.classical.remove(v)
    def bit_store(self,w,bit):
        for a, in parts(w):a.v=self.full if bit else 0
    def x(self,w):
        for a, in parts(w):a.v^=self.full
    def cx(self,u,v):
        for a,b in parts(u,v):
            assert a is not b
            self.cnt['cx']+=1
            b.v^=a.v
    def swap(self,u,v):
        for a,b in parts(u,v):a.v,b.v=b.v,a.v
    def ccx(self,a,b,z):
        assert len({a,b,z})==3 and isinstance(z,Q)
        self.T+=isinstance(a,Q) and isinstance(b,Q)
        self.cnt['ccx']+=1
        z.v^=a.v&b.v
    def init_and(self,a,b,z):
        assert not z.v
        self.cnt['init_and']+=1
        self.ccx(a,b,z)
    def del_and(self,a,b,z):
        # Matched AND erasure includes the correction for its own sign.
        assert z.v==a.v&b.v
        self.cnt['del_and']+=1
        z.v=0
    def cz(self,x,y):
        for a,b in parts(x,y):
            self.cnt['cz']+=1
            self.phase^=a.v&b.v
    def ccz(self,a,b,c):
        assert len({a,b,c})==3
        self.cnt['ccz']+=1
        self.T+=all(isinstance(v,Q) for v in (a,b,c))
        self.phase^=a.v&b.v&c.v
    def hmr(self,q,m):
        for a,b in parts(q,m):
            assert a in self.live and b in self.classical
            b.v=self.rng.getrandbits(self.N); self.hmr_count+=1
            self.phase^=a.v&b.v
            a.v=0
    def put(self,w,nums):
        assert len(nums)==self.N
        for i,v in enumerate(w):
            v.v=sum(((n>>i)&1)<<j for j,n in enumerate(nums))
    def data(self,w):
        return [sum(((v.v>>j)&1)<<i for i,v in enumerate(w)) for j in range(self.N)]

km=module('kickmix',q=Q,b=C,array=list,GF2Field=GF)
ft=defs('field_tensor')
qr=defs('quantum_reciprocal','xor_linear')
xor=qr.xor_linear
tw=defs('tower_inverse','rows_from_columns apply_inplace_linear quadratic_basis sum_trace kernel xor_product phase_linear phase_product erase_product norm_columns init_norm erase_norm',
    **{k:getattr(ft,k) for k in ('apply_linear','invert_binary_columns','invert_field_matrix','multiplication_tensor','parity_pivot','symmetric_tensor','accumulate_product','tensor_value')},xor_linear=xor)
base=defs('extension24_tensor',F=F,DELTA=2048)
s1=defs('s1_dual','dual tensor',base=base,F=F,mul=F.mul,MASK=4095)
g24=defs('gf24_nested_norm','mul24 inverse24',FIELD=F,DEFAULT_DELTA=2048)
du=defs('dual64_tensor',assign=True)
def main_modules():
    low=defs('lowspace_field','transpositions_three inverse_three',invert_binary_columns=ft.invert_binary_columns,rows_from_columns=tw.rows_from_columns,apply_inplace_linear=tw.apply_inplace_linear)
    defs('nested_norm_inverse','repay_norm_entry',inverse_three=low.inverse_three,xor_linear=xor,**{k:getattr(tw,k) for k in ('quadratic_basis','norm_columns','phase_linear','phase_product','kernel')})
    defs('scalar_inverse_phase','')
    wide=defs('quotient_phase62','phase_inverse_trace_twelve',BASE_MODULUS=0x43,multiplication_tensor=du.multiplication_tensor,accumulate_product=ft.accumulate_product,xor_linear=xor,**{k:getattr(tw,k) for k in ('quadratic_basis','apply_inplace_linear','norm_columns','phase_product','phase_linear')})
    import phase17_component
    wide.phase_trace_quotient_six=phase17_component.phase_trace_quotient_six
    import phase6
    return wide,phase6
sys.path.insert(0,str(root))
wide,phase6=main_modules()
if __name__=='__main__':
    print(tw.quadratic_basis(6),tw.quadratic_basis(12))
    print(len(s1.tensor()),len(du.multiplication_tensor()),len(tw.kernel(12)))
    for mode in ['wide','narrow']:
        b=Gates(128,391)
        den=b.alloc_qubits(12)
        num=b.alloc_qubits(12)
        b.put(den,list(range(128)))
        b.put(num,[b.rng.randrange(4096) for i in range(128)])
        if mode=='wide':wide.phase_inverse_trace_twelve(b,den,num)
        else:
            m=b.alloc_bits(12)
            b.put(m,[sum(tw.sum_trace(1<<i,F)<<i for i in range(12))]*128)
            phase6.phase(b,den,[(num,m,1)],None)
            b.free(m)
        ans=sum(tw.sum_trace(F.mul(n,F.pow(d,4094)),F)<<i for i,(d,n) in enumerate(zip(b.data(den),b.data(num))))
        print(mode,b.T,b.peak-24,b.hmr_count,(ans^b.phase).bit_count())
        assert not b.classical and ans==b.phase

