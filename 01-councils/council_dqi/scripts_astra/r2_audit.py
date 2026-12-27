# SPDX-License-Identifier: Apache-2.0
"""Actual release ledger and independent tests of the exact source-level route function."""
from field import *
import sys,zipfile,json,io,csv,hashlib,random,ast,types
from collections import Counter
import r2_route
def trace(x):
    y=0
    for _ in range(12):y^=x;x=sq(x)
    return y
dual=invcols([sum(trace(f(1<<j,1<<k))<<k for k in range(12))for j in range(12)])
class Row:
    def __init__(self,x=0,n=12):self.x=x;self.n=n
    def __len__(self):return self.n
    def __getitem__(self,j):
        assert self.n==1 and j==0
        return self
class Trial:
    def __init__(self):
        self.guard=[1];self.live=set()
        self.static=0;self.charge=0;self.phase=0
    def word(self,n=12,value=0):
        a=Row(value,n);self.live.add(a);return a
    def free(self,w):self.live.remove(w)
    def push_condition(self,bit):self.guard.append(self.guard[-1] & bit.x)
    def pop_condition(self):self.guard.pop()
    def x(self,b):b.x^=self.guard[-1]
    def bit_store(self,target,value,control=None):
        if self.guard[-1] and (control is None or control.x):target.x=int(value)
    def cx(self,a,b):
        if self.guard[-1]:b.x^=a.x
    def swap(self,a,b):
        if self.guard[-1]:a.x,b.x=b.x,a.x
    def scale(self,a,m,mi):
        if self.guard[-1]:
            assert f(m.x,mi.x)==1
            a.x=f(a.x,m.x)
    def product(self,a,m,b):
        if self.guard[-1]:b.x^=f(a.x,m.x)
    def trace(self,a,b):
        self.static+=62
        if self.guard[-1]:
            self.charge+=62;self.phase^=trace(f(b.x,fi(a.x)))
    def mask(self,a,m):
        self.static+=27
        if self.guard[-1] and m.x:
            self.charge+=27;self.phase^=dot(m.x,fi(a.x))
def routing(source):
    def inverse(b,x):
        r=b.word(12,fi(x.x))
        return r,[r]
    mods={'paired_phase62':dict(classical_word=Trial.word,classical_inverse=inverse,classical_scale=Trial.scale,
            trace_columns=lambda:(dual,None)),
          'quantum_reciprocal':dict(xor_linear=lambda b,x,t,cols:b.cx(Row(lin(cols,x.x)),t)),
          'tower_inverse':dict(xor_product=Trial.product),
          'quotient_phase62':dict(phase_inverse_trace_twelve=Trial.trace),
          'phase_inverse12':dict(phase_inverse_twelve_polynomial=Trial.mask)}
    keep={i:sys.modules.get(i)for i in mods}
    tests=charge_diff=0;deltas={};neg=0
    try:
        for i,k in mods.items():sys.modules[i]=types.SimpleNamespace(**k)
        scope={}
        exec(compile(source,'#47/multi_qphase.py','exec'),scope)
        rng=random.Random(49701)
        for knt in (2,4):
            for hasExtra in (False,True):
                for i in range(4096):
                    a=i
                    maskset=(i//2)%(1<<knt)
                    ms=[rng.randrange(1,4096)if maskset>>j&1 else 0 for j in range(knt)]
                    ys=[rng.randrange(4096)for _ in range(knt)]
                    extra=(rng.randrange(1,4096) if i&1 else 0)if hasExtra else None
                    expected=dot(extra or 0,fi(a))^total(dot(m,f(y,fi(a))) for m,y in zip(ms,ys))
                    results=[]
                    for fn in (scope['emit'],r2_route.emit):
                        b=Trial();den=Row(a);targets=[(Row(y),Row(m))for y,m in zip(ys,ms)]
                        fn(b,den,targets,b.word(12,extra)if hasExtra else None)
                        assert den.x==a and not b.live and len(b.guard)==1
                        assert [x.x for x,m in targets]==ys and [m.x for x,m in targets]==ms
                        assert b.phase==expected
                        results.append((b.static,b.charge))
                    d=results[0][0]-results[1][0];assert d==62*(knt-1)
                    deltas[knt]=d;charge_diff+=abs(results[0][1]-results[1][1])
                    if extra and not maskset:neg+=expected
                    tests+=1
        assert charge_diff==0 and neg
    finally:
        for i,v in keep.items():
            if v is None:del sys.modules[i]
            else:sys.modules[i]=v
    return dict(cases=tests,all_word_phase_errors=0,all_zero_fallback_omission_errors=neg,
                stage_delta_per_call=deltas,absolute_charged_difference=charge_diff)
def scan(src):
    # Reuse only the published #47 public parity planner. No builder or binary.
    ns={'__name__':'audit'}
    exec(compile(src,'trace_plan.py','exec'),ns)
    relations=tuple(ns['minimal_relations'](ns['SCAN']))
    ns['minimal_relations']=lambda points:iter(relations)
    rng=random.Random(4894)
    forms,linmask=ns['chart']()
    values=[[peval(p,x)for x in ns['SCAN']] for p in ([0],[1],[0]*35+[1],[rng.randrange(4096) for _ in range(36)])]
    curves={}
    for q in (889,888,885,884,883,877,875):
        lanes=q-875
        emits,closes,checks=ns['plan'](lanes=lanes)
        for poly in values:
            acc=0
            for i,y in enumerate(poly):
                w=sum(dot(v,y)<<j for j,v in enumerate(forms))
                neg=w^4095
                pa=(neg&(neg>>1))&0x155
                c=closes[i]
                if c>=0:
                    assert ((acc>>c)&1)^dot(w,linmask)^dot(pa,85)==(pa>>8)&1
                    acc&=~(1<<c)
                if dot(w,linmask)^dot(pa,0x155):acc^=emits[i]
                assert (pa==0x155 and neg>>10==3)==(y==0)
            assert not acc
        curves[q]=dict(lanes=lanes,checks=len(checks),static=11*4026-len(checks),cells=4*4026)
    return curves
def run():
    with zipfile.ZipFile(BASE/'source.zip') as s,zipfile.ZipFile(BASE/'evidence.zip')as e:
        get=lambda p:json.loads(e.read('release/'+p))
        raw=get('stack/calls.json')
        st=get('stack/stages.json')
        pl=get('stack/placement.json')
        rec=get('draws/official.json')
        census=json.loads(e.read('receipts/multiplication-sites-19.json'))
        accounting=list(csv.DictReader(io.StringIO(e.read('receipts/multiplication-sites-19.csv').decode())))
        t=Counter()
        for r in raw:
            p=r['path'];stage=r['stage'];cost=r['static_T']
            if 'multi_qphase.py:' in p:
                pre,line=p.split('multi_qphase.py:');fsite=pre.split(' > ')[-2]
                t[stage+' '+fsite+' '+line.split('/')[0]]+=cost
        route=routing(s.read('stack/code/multi_qphase.py').decode())
        numerator=sum(v for k,v in t.items()if k.endswith(' 33'))
        assert numerator==62*18
        assert sum(v for k,v in t.items()if k.endswith(' 43'))==27*4
        # Both repeated extraction inv24-site branches at 169 and one at node 0.
        assert get('stack/fusion_counts.json')['wide_closed_231']==3
        assert get('stack/fusion_counts.json')['scalar_return']==2
        route.update(raw_calls=dict(t),emit_calls=8,old=18*62+4*27,new=8*62+4*27,raw_static_removed=620)
        cs=pl['charts']['7'];u,v=cs['c']
        assert norm(u|(v<<12))==1 and cs['fully_split']>0
        assert all(int(x['unit'])==84 for x in accounting if x['block']=='endpoint')
        assert [int(r['repetitions'])for r in accounting if r['block']=='endpoint' and r['stage']=='extract']==[10,9]
        assert census['total']['endpoint']==39
        delta7=2*(84+9*166+84-4*183-5*186)
        assert delta7==0
        # Both #47 forward 16 reciprocals are narrow, including the fused ratio.
        c16=sum(r['static_T']for r in raw if r['stage']=='extract' and 'stack_core.py:154/deferred' in r['path'])
        assert c16==2*64,c16
        ce=s.read('stack/code/confluent_ext.py').decode()
        assert 'else:E=f' in ce and 'extraction.pop(\'E\')' in ce and 'b.cswap(E, W1, carry)' in ce
        assert 'if builder.num_allocated_qubits+13==WIDTH' in s.read('stack_core.py').decode()
        padding=s.read(next(x for x in s.namelist()if x.endswith('physical_locators.dat'))).decode()
        hit=[l.split() for l in padding.splitlines()if int(l.split()[2])==0]
        qfields=sorted({ka(2*x)for x in pl['order']})
        for d in qfields:assert all(sq(t)^t^d for t in range(4096))
        assert len(qfields)==17
        scanwidth=scan(s.read('trace_plan.py').decode())
    R=-math.log(2)/math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    T=rec['mean_T']
    score=lambda q,t:R*q*q*t/1e9
    curve={}
    for q in (889,888,885,884,883,877,895,901):
        base=T-542
        curve[q]=dict(flat=score(q,base),delta_to_reference=math.floor(base-304332000000/(R*q*q))+1,
           delta_to_299=math.floor(base-299000000000/(R*q*q))+1,
           scan_adjusted_static_approximation=score(q,base+scanwidth[q]['static']-44031)if q in scanwidth else None)
    return dict(source_sha=hashlib.sha256((BASE/'source.zip').read_bytes()).hexdigest(),
           measured_widths={x['stage']:[x['entry'],x['peak'],x['exit']] for x in st},alignment7=cs,
           standard_cost7=4*183+5*186,aligned_cost7=84+9*166+84,
           forward_node16_inv12_T=c16,early_flag_saving=2,route=route,
           padding_zero_constant=[int(x[0])for x in hit],padding_zero_tabulated_mass=sum(float(x[1]) for x in hit),
           scan_widths=scanwidth,projected_post_savings=542,projected_T=T-542,
           projected_B=score(889,T-542),wide901=score(901,T-4547),pareto=curve,
           old_kernels=census['per_stage'],service_domains=17*4096)
if __name__=='__main__':print(json.dumps(run(),indent=2))

