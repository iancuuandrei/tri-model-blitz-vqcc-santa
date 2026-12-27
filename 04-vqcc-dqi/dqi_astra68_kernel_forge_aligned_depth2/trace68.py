"""Replay the source generator on an allocation meter, never constructing a circuit.
Uses the Council's field and allocation model, with source-only import setup from project.py.
"""
import safety
from safety import check
import types,sys,os,json,atexit,inspect,random,csv,hashlib
from pathlib import Path
from collections import Counter
import wires as km
sys.modules['kickmix']=km
wd=Path(__file__).resolve().parent
root=wd/'clean'
os.environ.update(DQI_TRACE='0',WIDTH='889',DQI_VARIANT='Clean')
def setup(V,root):
    import accepted_runtime as ar
    v3=root/'controller_work/after_c5/integration_v3'
    sys.path.insert(0,str(v3))
    import integration_paths
    sys.path.insert(0,str(v3.parent/'release_v3/normalized'))
    import window_tensor_shared, local_flag_window, direct_carry_first2
    import integrated_pipeline as ip
    ip.configure(ip.Options(True,True,True,True))
    assert ip.Extractor is direct_carry_first2 and ip.Window is local_flag_window
    assert ip.Window.tensor is window_tensor_shared
    ar.load=lambda:types.SimpleNamespace(pipeline=ip)
    V.verify_components=lambda:None
    V.verify_preservation=lambda _:None
    V.configure()

def path(start):
    fs=[]
    f=sys._getframe(start)
    while f:
        c=f.f_code
        j=os.path.basename(c.co_filename)
        if j not in ('charge_trace.py','wires.py','trace68.py'):
            fs.append(f'{j}:{f.f_lineno}/{c.co_name}')
        if c.co_name=='<module>':break
        f=f.f_back
    return ' > '.join(reversed(fs))
class Meter(km.CircuitBuilder):
    def __init__(self):
        super().__init__()
        self.add=lambda n:None
        self.rng=random.Random(68000)
        self.L=[0]*889
        self.log=(wd/'gates.tsv').open('w',buffering=524288)
        self.paths={}
        self.groups={}
        self.prod=(wd/'products.jsonl').open('w')
        self.psid=-1
        self.count=0
        self.sigs={}
        self.scopes=[]
    def push_condition(self,*args,**kwargs):
        self.scopes.append(self.L.copy())
        super().push_condition(*args,**kwargs)
    def pop_condition(self,*args,**kwargs):
        before=self.scopes.pop()
        for i in self.live:
            if self.L[i]!=before[i]:self.L[i]=self.rng.getrandbits(128)
        super().pop_condition(*args,**kwargs)
    def alloc_qubits(self,n):
        x=super().alloc_qubits(n)
        for q in x:self.L[q]=self.rng.getrandbits(128)
        return x
    def ignore(self,*a,**kw):pass
    z=cz=neg=ignore
    def x(self,t,control=None):
        for a in km.seq(t):
            if type(a) is km.q:self.L[a]^=1 if control is None else self.rng.getrandbits(128)
    def cx(self,x,y,control=None):
        if type(x) is km.q and type(y) is km.q and control is None:
            self.L[y]^=self.L[x]
        elif type(y) is km.b or (type(y) in (km.array,list,tuple) and len(y) and type(y[0]) is km.b):return
        else:
            for a,c in km.lanes(x,y):
                if type(c) is km.q:
                    self.L[c]^=self.L[a] if type(a) is km.q and control is None else self.rng.getrandbits(128)
    def swap(self,x,y,control=None):
        for a,c in km.lanes(x,y):
            if type(a) is km.q:
                if control is None:self.L[c],self.L[a]=self.L[a],self.L[c]
                else:self.L[c],self.L[a]=self.rng.getrandbits(128),self.rng.getrandbits(128)
    def hmr(self,x,m,*args,**kw):
        for q in km.seq(x):self.L[q]=self.rng.getrandbits(128)
    def del_and(self,x,y,z,*args,**kw):self.hmr(z,None)
    def _triple(self,k,a,c,d,ctrl):
        if type(a) is km.q and type(c) is km.q and type(d) is km.q:
            if self.psid==-1:
                raw=path(2)
                key=self.paths.setdefault(raw,len(self.paths))
            else:key=-1
            self.log.write(f'{self.total}\t{self.name}\t{self.num_free_qubits}\t{self.psid}\t{key}\t{k}\t{int(ctrl is not None or self.depth>0)}\t{a.id}\t{c.id}\t{d.id}\t{self.L[a]:032x}\t{self.L[c]:032x}\t{self.L[d]:032x}\n')
            if k!=1:self.L[d]^=self.rng.getrandbits(128)
            if k==2:self.L[c]^=self.rng.getrandbits(128)
        super()._triple(k,a,c,d,ctrl)
    def product(self,orig,b,x,y,t,terms=None):
        assert self.psid==-1
        self.psid=self.count
        self.count+=1
        start=self.total
        data=dict(i=self.psid,stage=self.name,start=start,free=self.num_free_qubits,guard=self.depth,B=self.B-len(self.bfree),path=path(2))
        for nm,reg in zip('xyt',[x,y,t]):
            data[nm]=[q.id for q in reg]
            data[nm+'f']=[self.L[q] for q in reg]
        if terms is not None:
            data['terms_digest']=hashlib.sha256(str(list(map(tuple,terms))).encode()).hexdigest()
        if 'aligned_native.py' in data['path']:
            f=sys._getframe(1)
            while f and f.f_code.co_name!='altered':f=f.f_back
            assert f
            ctx=f.f_locals
            import aligned_native as al
            a,j,kind=ctx['a'],ctx['j'],ctx['kind']
            c=al.make(a);z0,z1,n0,n1,A0,B0,C0,D0,r,U,V=al.geometry(c['t'][0 if kind=='A' else j+1])
            data['align']=dict(a=a,j=j,kind=kind,reverse=ctx['reverse'],r=int(r),A=al.pack(A0),B=al.pack(B0),C=al.pack(C0),D=al.pack(D0),U=al.pack(U),V=al.pack(V))
            terms2=al.native_terms(a,j,kind)
            assert all(type(u) is int or int(u)==u for u,v,w in terms2)
            fn=wd/'aligned_terms'/f'{a}-{j}-{kind}.txt'
            fn.write_text(''.join(f'{u} {v} {w}'+chr(10) for u,v,w in terms2))
        z=orig(b,x,y,t,terms)
        data['T']=self.total-start
        self.psid=-1
        self.prod.write(json.dumps(data,separators=(',',':'))+'\n')
        return z

def install(b):
    import field_tensor as ft
    raw=ft.accumulate_product
    old=types.FunctionType(raw.__code__,raw.__globals__,raw.__name__,raw.__defaults__,raw.__closure__)
    def capture(builder,left,right,target,terms=None):
        if builder is _d68b and all(type(reg[0]) is km.q for reg in (left,right,target)):return builder.b.product(_d68orig,builder,left,right,target,terms)
        return _d68orig(builder,left,right,target,terms)
    assert not capture.__closure__
    raw.__globals__.update(_d68orig=old,_d68b=b)
    raw.__code__=capture.__code__
def run():
    (wd/'aligned_terms').mkdir(exist_ok=True)
    f=root/'stack/code/component.py'
    s=f.read_text(encoding='utf8')
    s=s[:s.index('b.complete()')]
    s=s.replace('close_sources=source_cache.activate(ROOT)','close_sources=lambda:None').replace('V7.configure()','setup(V7,ROOT)')
    s=s.replace('trace.install(V7, CE, inst, b, a.out)','trace.install(V7, CE, inst, b, a.out)\n    attach68(b)')
    sys.argv=['trace68.py','--src',str(root/'stack/conf_build'),'--out',str(root/'stack'),'fullnp']
    km.CircuitBuilder=Meter
    env=dict(__file__=str(f),__name__='diagnostic',setup=setup,attach68=install)
    old=atexit.register;atexit.register=lambda f,*a,**kw:None
    try:exec(compile(s,str(f),'exec'),env)
    finally:atexit.register=old;os.chdir(wd)
    b=env['b'].b
    b.prod.close();b.log.close()
    assert b.depth==0 and b.num_allocated_qubits==840
    tags={x['stage']:y['T']-x['T'] for x,y in zip(b.tags,b.tags[1:]+[dict(T=b.total)])}
    result=dict(Q=b.Q,static=b.total,guarded=b.tcond,stage=tags,B=b.B,products=b.count,
        bindings=dict(wave3=dict(env['wave3'].counts),core=dict(env['fusion_core'].counts)),peak_RSS=check())
    print(result)
    (wd/'ledger.json').write_text(json.dumps(result,indent=2))
    (wd/'paths.json').write_text(json.dumps(list(b.paths),indent=1))
    assert b.Q==889 and b.total==326536
    assert {s:t for s,t in tags.items() if t}==dict(zip('extract terminal synthesis converter chien converter_return synthesis_return terminal_return extract_return'.split(),[55498,6389,27720,42194,44031,47038,36102,7453,60111]))
if __name__=='__main__':run()

