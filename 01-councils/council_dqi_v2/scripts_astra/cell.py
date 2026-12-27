"""Bit-sliced execution of the #47 source cell plus dynamic lane routing."""
from chien import *
import ast,types,io
import wiremodel as km
def module(name,src,funcs):
    m=types.ModuleType(name)
    m.__dict__.update(km=km,bits=bits,chart=ns['chart'],cache=__import__('functools').cache)
    tree=ast.parse(src)
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in funcs]
    assert len(tree.body)==len(funcs)
    exec(compile(tree,name,'exec'),m.__dict__)
    sys.modules[name]=m
    return m
with archive(ZIP) as z:
    with zipfile.ZipFile(io.BytesIO(z.read('vendor/dqi_source.zip'))) as v:
        for name,funcs in [('field_tensor',['invert_binary_columns']),('tower_inverse',['apply_inplace_linear','rows_from_columns']),
                           ('narrow_field130',['_selected_parity_ccz'])]:
            module(name,v.read(next(path for path in v.namelist() if path.endswith('/'+name+'.py'))),funcs)
    cell=module('trace_scan',z.read('trace_scan.py'),['cell']).cell
with archive(EVID) as e:
    poly=json.loads(e.read('release/stack/scan_fusion_calls.json'))['M']
    assert all(mul(mul(x,ev(U,x)),ev(poly,x))==v for x,v in zip(SCAN,DIV))
N=4096
ALL=(1<<N)-1
def pack(vals,bits0):
    return [sum((v>>j&1)<<i for i,v in enumerate(vals)) for j in range(bits0)]
class Test:
    def __init__(self):
        self.xs=[];self.guards=[ALL];self.phase=0;self.charges=[];self.deletes=0
    @property
    def a(self):return self.guards[-1]
    def push_condition(self,w):self.guards.append(self.a&self.xs[w])
    def pop_condition(self):self.guards.pop()
    def alloc_bits(self,n):
        w=len(self.xs);self.xs.extend([0]*n)
        return list(range(w,w+n))
    def free(self,w):pass
    def bit_store(self,target,val,control=None):
        active=self.a
        if control is not None:
            active&=reduce(int.__or__,(self.xs[i] for i in km.seq(control)),0)
        for t in km.seq(target):
            if val:self.xs[t]|=active
            else:self.xs[t]&=~active
    def x(self,w):
        for i in km.seq(w):self.xs[i]^=self.a
    def swap(self,i,j):
        d=(self.xs[i]^self.xs[j])&self.a;self.xs[i]^=d;self.xs[j]^=d
    def cx(self,i,j):self.xs[j]^=self.xs[i]&self.a
    def ccz(self,i,j,k):
        self.phase^=self.a&self.xs[i]&self.xs[j]&self.xs[k]
        self.charges.append(self.a)
    def init_and(self,i,j,k):
        assert self.xs[k]&self.a==0
        self.xs[k]|=self.xs[i]&self.xs[j]&self.a
        self.charges.append(self.a)
    def del_and(self,i,j,k):
        # The coefficient of each distinct HMR sign is zero identically.
        assert (self.xs[k]^(self.xs[i]&self.xs[j]))&self.a==0
        self.xs[k]&=~self.a
        self.deletes+=1
def adaptive(b,d,v,m,lad,acc,out,closing):
    # Classical signals represent a one-hot-or-zero closing index and a
    # disjoint 14-bit fanout. All can vary across the bit-sliced shots.
    from tower_inverse import apply_inplace_linear,rows_from_columns
    from field_tensor import invert_binary_columns
    from narrow_field130 import _selected_parity_ccz
    rows,lin0=ns['chart']()
    inv=tuple(invert_binary_columns(rows_from_columns(rows)))
    active,fresh=b.alloc_bits(2)
    b.bit_store(active,True,control=m)
    b.bit_store(fresh,True);b.bit_store(fresh,False,control=closing)
    b.push_condition(active)
    apply_inplace_linear(b,d,rows)
    for j in range(14):
        b.push_condition(closing[j]);b.swap(acc[j],lad[4]);b.pop_condition()
    for j in range(14):
        b.push_condition(out[j])
        for k in bits(lin0):b.cx(d[k],acc[j])
        b.pop_condition()
    for j in range(14):
        b.push_condition(closing[j])
        for k in bits(lin0):b.cx(d[k],lad[4])
        b.pop_condition()
    b.x(d)
    for k in range(4):b.init_and(d[2*k],d[2*k+1],lad[k])
    for j in range(14):
        b.push_condition(closing[j])
        for q in lad[:4]:b.cx(q,lad[4])
        b.pop_condition()
    b.push_condition(fresh);b.init_and(d[8],d[9],lad[4]);b.pop_condition()
    for j in range(14):
        b.push_condition(out[j])
        for q in lad[:5]:b.cx(q,acc[j])
        b.pop_condition()
    factors=[*lad[:5],d[10],d[11]]
    operands=[(factors[0],factors[1])]+[(lad[4+i],factors[i+1]) for i in range(1,5)]
    for i,(l,r) in enumerate(operands):b.init_and(l,r,lad[5+i])
    _selected_parity_ccz(b,lad[9],d[11],[v],m)
    for i in reversed(range(5)):b.del_and(*operands[i],lad[5+i])
    for i in reversed(range(5)):b.del_and(d[2*i],d[2*i+1],lad[i])
    b.x(d)
    apply_inplace_linear(b,d,inv)
    b.pop_condition()
def run():
    rng=random.Random(58113)
    tests=deletes=0
    for t in range(36):
        alt=t>=16
        b=Test()
        d=b.alloc_bits(12);v=b.alloc_bits(12);m=b.alloc_bits(12)
        w=b.alloc_bits(10);a=b.alloc_bits(14)
        outs=b.alloc_bits(14);ends=b.alloc_bits(14)
        inputs=list(range(N)) if t%2==0 else [0]*N
        vm=[rng.randrange(4096) for _ in inputs]
        mask=[0 if i%7==0 else rng.randrange(4096) for i in inputs]
        clos=[((i+t)%15)-1 if mask[i] else -1 for i in inputs] if alt else [t%15-1]*N
        end=[0 if z<0 else 1<<z for z in clos]
        o=[(rng.getrandbits(14)&~h if mask[i] else 0) if alt else 0x2aab&~h for i,h in enumerate(end)]
        before=[];after=[];cost=[]
        for i,x in enumerate(inputs):
            f=trtab[mul(x,mul(x,x))]^1
            base=rng.getrandbits(14)&~end[i]
            before.append(base^(end[i] if f else 0))
            after.append(base^(o[i] if f else 0))
            cost.append((11-int(clos[i]>=0)) if mask[i] else (0 if alt else 5-int(clos[i]>=0)))
        for addr,vals in [(d,inputs),(v,vm),(m,mask),(a,before),(outs,o),(ends,end)]:
            b.xs[addr[0]:addr[-1]+1]=pack(vals,len(addr))
        old=b.xs[:36]
        if alt:adaptive(b,d,v,m,w,a,outs,ends)
        else:cell(b,d,v,m,w,a,o[0],clos[0])
        assert old==b.xs[:36] and not any(b.xs[i] for i in w)
        assert [b.xs[i] for i in a]==pack(after,14)
        assert b.phase==sum((int(not x)&parity(v0&m0))<<i for i,(x,v0,m0) in enumerate(zip(inputs,vm,mask)))
        assert all(sum((h>>i)&1 for h in b.charges)==v0 for i,v0 in enumerate(cost))
        assert len(b.guards)==1 and len(b.charges)==(11 if alt else 11-int(clos[0]>=0))
        tests+=N;deletes+=b.deletes*N
    d=dict(cases=tests,release=16*N,adaptive=20*N,delete_checks_including_guard_off=deletes,
           scratch=24,conditional_static_max=11,public_divisors_checked=len(DIV))
    print(d);dump('cell.json',d)
if __name__=='__main__':run()
