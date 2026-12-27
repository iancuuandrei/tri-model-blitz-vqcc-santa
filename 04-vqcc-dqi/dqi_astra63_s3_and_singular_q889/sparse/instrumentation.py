# SPDX-License-Identifier: Apache-2.0
"""Instrumentation for the Voodoo v12 / Liston m4 build. No simulation here."""
from pathlib import Path
from functools import wraps, lru_cache
import ast, json, os, sys, time
base=Path(__file__).resolve().parent
t0=time.monotonic()
def stamp(*args):print(round(time.monotonic()-t0,1),*args,flush=True)

# The private v12 extraction is immutable. Cache repeated metadata lookups for
# the *compiler* only, to avoid repeated 9P round trips on the Windows mount.
def cache_sources(root):
    global old_lstat,old_stat,old_resolve,old_open
    import io
    old_lstat=os.lstat
    old_stat=Path.stat
    old_resolve=Path.resolve
    old_open=Path.open
    prefix=str(root/'controller_work')+'/'
    @lru_cache(maxsize=4096)
    def pathstat(p):return old_stat(p)
    @lru_cache(maxsize=4096)
    def pathresolve(p):return old_resolve(p)
    @lru_cache(maxsize=4096)
    def pathdata(p):
        with old_open(p,'rb') as f:return f.read()
    @lru_cache(maxsize=4096)
    def lstat(p):return old_lstat(p)
    def ls(p,*a,**kw):
        if not a and not kw and isinstance(p,str) and prefix.startswith(p+'/'):return lstat(p)
        if not a and not kw and isinstance(p,str) and p.startswith(prefix):return lstat(p)
        return old_lstat(p,*a,**kw)
    def op(p,mode='r',*a,**kw):
        if mode=='rb' and not a and not kw and str(p).startswith(prefix):return io.BytesIO(pathdata(p))
        return old_open(p,mode,*a,**kw)
    os.lstat=ls
    Path.open=op
    Path.resolve=lambda p,*a,**kw:pathresolve(p) if not a and not kw and str(p).startswith(prefix) else old_resolve(p,*a,**kw)
    Path.stat=lambda p,*a,**kw:pathstat(p) if not a and not kw and str(p).startswith(prefix) else old_stat(p,*a,**kw)
    stamp('loading v12 with cached immutable compiler sources')
def finish_cache():
    os.lstat=old_lstat
    Path.resolve=old_resolve
    Path.open=old_open
    Path.stat=old_stat

def toom12():
    """Load only the compiler's six arithmetic helpers on a no-Cirq rebuild."""
    import kickmix as km
    f=km.GF2Field(12)
    path=base/'vendor/scripts/cirq_gf2_tower.py'
    module=ast.parse(path.read_text())
    need={'_toom4_quartic_terms','_toom4_tower12_raw_terms','_gf8_toom4_mul12','_gf_sub_mul','_sub_inv_gf','_karatsuba_terms'}
    bodies=[v for v in module.body if isinstance(v,ast.FunctionDef) and v.name in need]
    assert len(bodies)==len(need)
    scope=dict(lru_cache=lru_cache)
    exec(compile(ast.Module(body=bodies,type_ignores=[]),str(path),'exec'),scope)
    terms=tuple(scope['_toom4_quartic_terms'](12,f.modulus))
    assert len(terms)==42
    for i in range(12):
        for j in range(12):
            val=0
            for u,v,w in terms:
                if u>>i&1 and v>>j&1:val^=w
            assert val==f.mul(1<<i,1<<j)
    if (base/'tower_terms.json').exists():
        assert [list(t) for t in terms]==json.loads((base/'tower_terms.json').read_text())['terms']
    return terms

class Meter:
    """Observe the native builder without changing its qubit allocation decisions."""
    def __init__(self,b,out):
        self.b=b
        self.out=out
        self.stages=[]
        self.hits=0; self.multipliers={}
        self.peak=0
        self.stage('registers')
    def __getattr__(self,key):
        x=getattr(self.b,key)
        if callable(x):setattr(self,key,x)
        return x
    def alloc_qubits(self,*a,**kw):
        v=self.b.alloc_qubits(*a,**kw)
        self.peak=max(self.peak,self.b.num_allocated_qubits)
        return v
    def stage(self,label):
        q=self.b.num_allocated_qubits
        if self.stages:
            self.stages[-1].update(peak=max(q,self.peak),exit=q)
        if label:
            self.stages.append(dict(stage=label,entry=q))
            self.peak=q
            self.b.info_tag('hybrid/'+label)
            stamp(label,q)
    def complete(self):
        self.stage(None)
        assert self.stages[-1]['exit']==840
        (self.out/'stages.json').write_text(json.dumps(self.stages,indent=2))
        (self.out/'terms_used.json').write_text(json.dumps(dict(google_products=self.hits),indent=2))

def install(V, CE, inst, b, out):
    import field_tensor as ft
    import tower_inverse as tower
    import kickmix as km
    terms=toom12()
    (out/'google_terms.json').write_text(json.dumps(terms))
    # Keep upstream extension-field kernels. Route every default GF4096 XOR
    # product through the exact, basis-verified Google tensor.
    raw=ft.accumulate_product
    native=ft.multiplication_tensor()
    assert len(native)==len(terms)
    original=raw.__code__
    import types
    run=types.FunctionType(original,raw.__globals__,raw.__name__,raw.__defaults__,raw.__closure__)
    def selected(builder,left,right,target,terms=None):
        if terms is None or terms is _astra_native:
            _astra_meter.hits+=1; _record_product(_astra_meter,builder,left,right,target)
            terms=_astra_google
        return _astra_product(builder,left,right,target,terms)
    assert not selected.__closure__
    raw.__globals__.update(_record_product=record_product,_astra_native=native,_astra_meter=b,_astra_google=terms,_astra_product=run)
    raw.__code__=selected.__code__
    def boundary(owner,name,label):
        before=getattr(owner,name)
        @wraps(before)
        def marked(*a,**kw):
            b.stage(label)
            return before(*a,**kw)
        setattr(owner,name,marked)
    boundary(V.Adaptive,'open_gauge','mask_projection')
    boundary(V,'emit_key_prefix','geometry')
    boundary(inst['ext'],'prefix','extract')
    boundary(CE.EN.SeqEnd if hasattr(CE,'EN') else sys.modules['endnode'].SeqEnd,'forward','terminal')
    boundary(V.Adaptive,'emit_scan','chien')
    boundary(V,'emit_key_closing','synthesis_return')
    boundary(sys.modules['endnode'].SeqEnd,'reverse','terminal_return')
    boundary(inst['ext'],'closing','extract_return')
    boundary(V.Adaptive,'close_gauge','mask_restore')
    prefix=V.P.Synthesis.emit_prefix
    @wraps(prefix)
    def synth(*args,**kwargs):
        if b.stages[-1]['stage']!='synthesis':b.stage('synthesis')
        return prefix(*args,**kwargs)
    V.P.Synthesis.emit_prefix=synth
    stamp('installed Google 42-term tensor, source-only extractor and stage metering')

def record_product(meter,builder,left,right,target):
    # Records calls on all builders, distinguishing helper-only emissions.
    f=sys._getframe(2)
    loc=[]
    while f is not None and len(loc)<4:
        loc.append(os.path.basename(f.f_code.co_filename)+':'+str(f.f_lineno)+'/'+f.f_code.co_name)
        f=f.f_back
    k=' '.join((meter.stages[-1]['stage'],'active' if builder is meter else type(builder).__name__,*(str(len(v)) for v in (left,right,target)),*loc))
    meter.multipliers[k]=1+meter.multipliers.get(k,0)
