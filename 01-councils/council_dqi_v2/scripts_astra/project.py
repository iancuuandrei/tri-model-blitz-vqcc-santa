"""Replay #47 source calls with a compact non-executable wire-dependency projection.
CPython 3.13 only. Does not use native Kickmix or serialize a circuit."""
from common import *
import io, tempfile, types, inspect, importlib, re, collections
import wiremodel as km
sys.modules['kickmix']=km
os.environ.update(DQI_TRACE='0',WIDTH='889')
ME=Path(__file__).name
def unpack(root):
    def copy(z,paths,base):
        for name in paths:
            p=base/name
            assert p.resolve().is_relative_to(root) and p.suffix.lower() in ('.py','.json','.dat','.txt')
            p.parent.mkdir(exist_ok=True,parents=True)
            with z.open(name) as a,p.open('wb') as b:
                while data:=a.read(65536):b.write(data)
    with archive(ZIP) as z:
        copy(z,[n for n in z.namelist() if (n.startswith(('stack/','vendor/scripts/')) or '/' not in n)
                and n.endswith(('.py','.json','.dat','.txt'))],root)
        inner=z.read('vendor/dqi_source.zip')
        assert hashlib.sha256(inner).hexdigest()=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
        with zipfile.ZipFile(io.BytesIO(inner)) as v:
            copy(v,[x.filename for x in v.infolist() if x.filename.startswith('dqi_source/src/')
                   and x.filename.endswith(('.py','.json','.dat','.txt')) and x.file_size<500000],
                    root/'stack/conf_build')
def setup(V,root):
    # Diagnostic import shim selects the same arithmetic modules as the normalized v3 loader.
    # No claim of passing the upstream native binary/inventory gates.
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
def monitor(builder):
    # Trace mechanical invocation boundaries. No frame references persist after a callback.
    with archive(EVID) as e:
        rows=json.loads(e.read('release/stack/calls.json'))
    select=set()
    for row in rows:
        for f in row['path'].split(' > '):
            file,func=f.rsplit('/',1)
            select.add((file.rsplit(':',1)[0],func))
    ignore={'marked','selected','synth','complete','<module>','<genexpr>','<listcomp>','<lambda>','run'}
    extra={'xor_product','product','phase_product','accumulate_product','cell','each','point_cell','emit_prefix',
           'inverse_twelve_deferred','mul_keep','restore','zero_xor','old_double','aligned','altered',
           'plain_query','aligned_half','jb186_clean','kindA','kindB','emit_norm','init_norm','phase','fusion',
           'zero_phase','phase_inverse_trace_twelve','phase_affine_quotient','del_and','zero24'}
    mon=sys.monitoring
    tid=4
    mon.use_tool_id(tid,'wire-dependencies')
    flags=mon.events
    fp=(OUT/'calls.tsv').open('w',encoding='utf8',newline='',buffering=524288)
    fp.write('id\tparent\tfile\tfunction\tline\tbegin\tend\tT_begin\tT_end\tallocated\tstage\n')
    stack=[]
    tick=0
    @__import__('functools').cache
    def track(co):
        if co.co_flags&inspect.CO_GENERATOR:return None
        nm=co.co_name
        file=os.path.basename(co.co_filename)
        if file=='contextlib.py':return None
        return file if nm not in ignore and (file,nm) in select or (nm in extra and file not in ('wiremodel.py','charge_trace.py')) else None
    def entry(co,offset):
        nonlocal tick
        file=track(co)
        if not file:return mon.DISABLE
        if not builder.tracing:return
        tick+=1
        stack.append((tick,stack[-1][0] if stack else 0,file,co.co_name,co.co_firstlineno,builder.pos,builder.total,builder.num_allocated_qubits,builder.name))
    def leave(co,offset,value):
        if not track(co):return mon.DISABLE
        if not builder.tracing:return
        i,j,file,nm,line,start,t0,a,st=stack.pop()
        assert co.co_name==nm,(co,nm)
        if t0!=builder.total:
            fp.write(f'{i}\t{j}\t{file}\t{nm}\t{line}\t{start}\t{builder.pos}\t{t0}\t{builder.total}\t{a}\t{st}\n')
    mon.register_callback(tid,flags.PY_START,entry)
    mon.register_callback(tid,flags.PY_RETURN,leave)
    mon.set_events(tid,flags.PY_START|flags.PY_RETURN)
    return fp,stack
def execute(root):
    out=root/'stack'
    file=out/'code/component.py'
    source=file.read_text(encoding='utf8')
    source=source[:source.index('c = b.finish_circuit()')]
    source=source.replace('close_sources=source_cache.activate(ROOT)','close_sources=lambda:None').replace('V7.configure()','setup(V7,ROOT)')
    source=source.replace('S = [b.create_quantum_register','b.b.begin((OUT/"quantum.dep.z").open("wb"))\nfp,frames=monitor(b.b)\nS = [b.create_quantum_register',1)
    sys.argv=[ME,'--src',str(out/'conf_build'),'--out',str(out),'fullnp']
    env=dict(__file__=str(file),__name__='diagnostic',setup=setup,monitor=monitor,OUT=OUT)
    hooks=[]
    old=atexit.register
    atexit.register=lambda f,*args,**kw:hooks.append((f,args,kw))
    try:exec(compile(source,str(file),'exec'),env)
    finally:atexit.register=old
    for f,args,kw in reversed(hooks):f(*args,**kw)
    sys.monitoring.set_events(4,0)
    env['fp'].close()
    assert not env['frames']
    b=env['b'].b
    b.close()
    info=dict(scopes=b.tags,raw_T=b.total,projected_clock=b.pos,max_qubits=b.Q,counts=dict(b.cnt),bits=b.B)
    dump('replay.json',info)
    print({k:v for k,v in info.items() if k!='scopes'})
    with archive(EVID) as e:
        assert json.loads((out/'stages.json').read_text())==json.loads(e.read('release/stack/stages.json'))
        assert b.total==327814 and b.Q==889 and b.depth==0
        assert [j['T']-i['T'] for i,j in zip(b.tags,b.tags[1:])]==[0,0,0,55560,6389,27720,42229,44031,47324,36102,7772,60687]
        print('raw peak ledger and T reconcile')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=BASE,prefix='projection-') as name:
        root=Path(name).resolve()
        assert root.parent==BASE and root.name.startswith('projection-')
        unpack(root)
        try:execute(root)
        finally:os.chdir(BASE)
