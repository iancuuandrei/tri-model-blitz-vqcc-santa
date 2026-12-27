"""Tag-free T1, X-basis measurement cleanup and a checkpoint comparator."""
from prefix import cell,lin
from cellsearch import canonical,combos
from gates import x as flip,ccx,cx,HEADER
from common import *
from fractions import Fraction
from collections import Counter
import io
FLAG=30
THRESH=2030661
CARRIES=[[0,1],[22,23],[24,25,26],[27,28,29]]
class Builder:
    def __init__(self):self.ops=[];self.n=0;self.charge=Counter();self.stage='';self.level=0
    def add(self,*rows):
        self.ops.extend(rows)
        self.charge[self.stage]+=sum(r.startswith(('CCX ','CSWAP ','CCZ ')) for r in rows)*2.**-self.level
    def measure(self,q):
        r=self.n;self.n+=1;self.add(f'HMR q{q} b{r}');return r
    def push(self,m):self.add(f'PUSH_CONDITION if b{m}');self.level+=1
    def pop(self):self.level-=1;self.add('POP_CONDITION')
    def cphase(self,a,b,m=None):
        self.add(f'CZ q{a} q{b}'+('' if m is None else f' if b{m}'))
    def erase(self,a,b,q):
        m=self.measure(q)
        self.cphase(a,b,m)
    def condand(self,a,b,q):self.add(ccx(a,b,q))
def comparator(B,erase=False,block=(3,3,3,3,3,3,3)):
    # c_i = [low x through i <= low threshold]. Skip the trailing one.
    assert sum(block)==21 and THRESH&3==1
    spare=list(range(22,30))
    start=1;used=[]
    if erase:B.push(B.measure(FLAG))
    def node(xi,prev,dest,mode):
        if prev is None:
            if mode=='phase':raise AssertionError
            B.add(cx(xi,dest),flip(dest))
            return
        high=(THRESH>>xi)&1
        # c_i = 1-X_i(1-c_{i-1}) for t_i=1, or (1-X_i)c_{i-1} for t_i=0.
        v=prev if high else xi
        if mode=='drop' and high:B.add(flip(dest))
        B.add(flip(v))
        if mode=='make':B.condand(xi,prev,dest)
        elif mode=='drop':B.erase(xi,prev,dest)
        else:
            assert mode=='phase'
            B.cphase(xi,prev)
            if high:B.add('NEG')
        B.add(flip(v))
        if mode=='make' and high:B.add(flip(dest))
    def group(part,phase=False):
        prev,steps=part
        internal=[]
        for i,q in steps[:-1]:
            node(i,prev,q,'make')
            internal.append((i,prev,q));prev=q
        i,q=steps[-1]
        node(i,prev,q,'phase' if phase else 'make')
        for i,a,w in reversed(internal):node(i,a,w,'drop')
    for j,lenj in enumerate(block):
        last=j+1==len(block)
        out=FLAG if last else spare[j]
        tmp=spare[j if last else j+1:]
        assert lenj-1<=len(tmp)
        spec=(spare[j-1] if j else None, list(zip(range(start,start+lenj),tmp[:lenj-1]+[out])))
        group(spec,erase and last)
        if not last:used.append(spec)
        start+=lenj
    # A checkpoint is retired only after the later group no longer needs it.
    for spec in reversed(used):
        m=B.measure(spec[1][-1][1])
        B.push(m);group(spec,True);B.pop()
    if erase:B.pop()
def code_rows():
    # r = N mod 4. T1 = 9*K^2*(N//4)+d, K=3+2b, d=round(9*K^2*r/4).
    # Write d = ((c1*3+c2)*K+c3)*K+c4 using mixed radix.
    values=[];rows=[]
    for b in range(2):
        k=3+2*b
        for r in range(4):
            d=(9*k*k*r+2)//4
            c1,c2,c3,c4=d//(3*k*k),d//(k*k)%3,d//k%k,d%k
            assert ((3*c1+c2)*k+c3)*k+c4==d
            values.append(c1+(c2<<2)+(c3<<4)+(c4<<7))
            rows.append([b,r,d,c1,c2,c3,c4])
    return rows,[sum(((v>>i)&1)<<j for j,v in enumerate(values)) for i in range(10)]
def code_gates():
    # Build the six-dimensional space of functions vanishing for r=0.
    # A linear change of basis turns those functions into ten carry lines.
    rows,target=code_rows()
    wires=sum(CARRIES,[])
    nonlinear=[(0,1,22),(FLAG,0,23),(FLAG,1,24),(FLAG,22,25)]
    basis=[0xaa,0xcc,0x88,0xa0,0xc0,0x80]
    assert len(canonical(target))==6
    # Reduce the dependent output rows to zero by CNOT elimination.
    out=target[:]
    back=[]
    chosen=[]
    for i,v in enumerate(out):
        span=combos([out[j] for j in chosen])
        if v not in span:
            chosen.append(i)
        else:
            for k,j in enumerate(chosen):
                if span.index(v)>>k&1:
                    back.append(cx(wires[j],wires[i]))
                    out[i]^=out[j]
            assert out[i]==0
    front=[]
    labels=list(range(10))
    for j,d in reversed(list(enumerate(chosen))):
        if j==d:continue
        front.extend([cx(wires[j],wires[d]),cx(wires[d],wires[j]),cx(wires[j],wires[d])])
        labels[j],labels[d]=labels[d],labels[j]
    assert [labels[i] for i in chosen]==list(range(6))
    mid=lin(basis,[out[j] for j in chosen],[wires[j] for j in chosen])
    return nonlinear,front+mid+back[::-1]
def emit(mode='hmr',block=(3,3,3,3,3,3,3)):
    B=Builder()
    B.stage='comparison'
    comparator(B,False,block)
    B.stage='pack'
    nonlinear,linear=code_gates()
    for a,b,q in nonlinear:B.condand(a,b,q)
    B.add(*linear)
    cells=json.load(open('cells.json'))
    data=list(range(2,22))
    stages=[]
    for i,(a,carry) in enumerate(zip(((3,),(3,),(3,5),(3,5)),CARRIES)):
        B.stage=f'multiply{i}'
        stage=[]
        for w in data:
            stage.extend(cell(a,cells[str(a)],[w]+carry+([FLAG] if i>=2 else [])))
        B.add(*stage);stages.append(stage)
        data+=carry
        if i==2:
            # T1//K < 2^26 over the actual domain.
            assert len(data)==27 and data[-1]==26
            data.pop()
    forward=B.ops[:]
    assert len(data)==29
    B.stage='undo_multiply'
    for stage in reversed(stages):B.add(*stage[::-1])
    B.stage='unpack'
    B.add(*linear[::-1])
    for a,b,q in reversed(nonlinear):
        if mode=='hmr':B.erase(a,b,q)
        else:B.condand(a,b,q)
    B.stage='erase_direction'
    comparator(B,True,block)
    assert B.level==0
    return B,forward,B.ops[len(forward):],data[:27]
def simulate():
    km=kickmix()
    B,fwd,rev,data=emit()
    nop=['X q34','X q34']
    lines=HEADER+'\n'.join(nop+fwd+rev)+'\n'
    ckt=km.Circuit(lines)
    mem=io.BytesIO();ckt.to_file(mem,format='kmb')
    assert ckt==km.Circuit.from_file(io.BytesIO(mem.getvalue()),format='kmb')
    a=km.Circuit(HEADER+'\n'.join(nop+fwd)+'\n')
    b=km.Circuit('\n'.join(rev)+'\n')
    peak_live=[q for q in range(35) if q not in data+[FLAG]+[31,32,33,34]]
    assert len(peak_live)==3
    reg=lambda ids: km.array([km.q(j) for j in ids])
    allq=reg(list(range(35)))
    def mask(v,n):return ((v[None,:]>>np.arange(n)[:,None])&1)!=0
    total=0;total_f=0;maxv=0;acc=hashlib.sha256()
    for xs in chunks(8192):
        k,n=scale(xs)
        sim=km.Simulator(batch_size=len(xs),seed=71+int(xs[0]),counting_operations=True,debug_print=False)
        old=mask(n|(k<<31),35)
        sim.clear_for_shot();sim.write_across_shots(allq,old)
        sim.do(a)
        sign=(n<=THRESH).astype(I)
        t=(n*(81+144*sign)+2)>>2
        maxv=max(maxv,int(t.max()))
        bits=sim.read_across_shots(allq)
        assert np.array_equal(bits[data],mask(t,27)) and np.array_equal(bits[FLAG],sign)
        assert np.array_equal(bits[31:],mask(k,4)) and not bits[peak_live].any()
        assert not sim.read_phase_flipped_across_shots().any()
        acc.update(t.astype('<u4').tobytes())
        total_f+=sim.operation_statistics().num_toffoli_like
        sim.do(b)
        assert np.array_equal(sim.read_across_shots(allq),old)
        assert not sim.read_phase_flipped_across_shots().any()
        total+=sim.operation_statistics().num_toffoli_like
    d=dict(method='Native Q35 on normalized inputs plus scale, tags folded into first-step carries',
        cases=N,expected=dict(B.charge),expected_total=sum(B.charge.values()),static_products=ckt.operation_statistics().num_toffoli_like,
        sampled_forward=total_f/N,sampled_total=total/N,num_ops=len(ckt),measurements=B.n,Q=ckt.num_qubits,
        word_wires=data,zero_at_cut=peak_live,retained_tags=0,all_clear=True,phase_errors=0,failures=0,
        kmx=hashlib.sha256(lines.encode()).hexdigest(),kmb=hashlib.sha256(mem.getvalue()).hexdigest(),
        t1_hash=acc.hexdigest(),max_T1=maxv,carries=code_rows()[0],sim=digest(km.__file__))
    print(d)
    save('r2_prefix',d,['r2_prefix.py','common.py','cells.json','prefix.py','gates.py','cellsearch.py'])
if __name__=='__main__':simulate()
