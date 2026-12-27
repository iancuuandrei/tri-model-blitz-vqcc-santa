"""Integration probe. Recompute allocation and raw static counts in an isolated source tree.
Ignore linear gates. Never creates a native circuit. Never reads a binary program.
"""
from r2_base import *
import project,tempfile,wiremodel as km
from collections import Counter
import r2_stream
class Meter(km.CircuitBuilder):
    def __init__(self):
        super().__init__();self.add=lambda n:None
    def ignore(self,*a,**kw):return
    x=z=cx=cz=swap=hmr=del_and=neg=ignore
def apply_to(root,patch):
    # Apply only the source hunks, in memory, with exact context. No git state.
    xs=patch.read_text(encoding='utf-8-sig').splitlines()
    i=0
    while i<len(xs):
        if not xs[i].startswith('+++ b/') or not xs[i].endswith('.py'):
            i+=1;continue
        rel=xs[i][6:]
        f=(root/rel).resolve();assert f.is_relative_to(root)
        src=f.read_text(encoding='utf-8-sig').splitlines() if f.exists()else[]
        new=[];i+=1;k=0
        while i<len(xs)and xs[i].startswith('@@'):
            m=re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@',xs[i]);assert m
            n,A,t,B=[int(x or 1)for x in m.groups()]
            n=max(0,n-1);assert n>=k
            new+=src[k:n];k=n;i+=1
            r=w=0
            while r<A or w<B:
                if xs[i].startswith('\\'):i+=1;continue
                a,l=xs[i][0],xs[i][1:];i+=1;assert a in ' +-'
                if a!='+':
                    assert src[k]==l,(f,k,src[k],l);k+=1;r+=1
                if a!='-':new.append(l);w+=1
            assert r==A and w==B
        assert new,(f,i);new+=src[k:]
        v='\n'.join(new)+'\n';compile(v,str(f),'exec');f.write_text(v,encoding='utf8')
def code(root,q):
    assert sha(P49)=='2c8fc25f0a5878d9c7503e37b228120b919e85203052bc9d3c4e6188503c3e49'
    assert sha(S53/'leaf.diff')=='4ce9c989f40f6ecfbf57479f1777a0dbafa4b1ff61d793fd160d82e2f3428319'
    for patch in (P49,S53/'leaf.diff'):apply_to(root,patch)
    # The record was created on C. The same n returns on carry instead.
    # Respect the old record's physical identity requirement via free SWAPs.
    file=root/'r2_early.py';src=file.read_text()
    old="    A.repay_source_masks(b,carry,tok.old_source)"
    fix="""    assert tuple(C)==tok.old_source.source and set(C).isdisjoint(carry)
    b.swap(C,carry)
    A.repay_source_masks(b,C,tok.old_source)
    b.swap(C,carry)"""
    assert src.count(old)==1
    import difflib
    fixed=src.replace(old,fix)
    (W/'early_fix.diff').write_text(''.join(difflib.unified_diff(src.splitlines(True),fixed.splitlines(True),fromfile='a/r2_early.py',tofile='b/r2_early.py')),encoding='utf8')
    file.write_text(fixed)
    if q==900:
        z=root/'stack/code/npclose.py'
        v=z.read_text()
        i=v.index('    child = init_norm(');j=v.index('    if earlier is not None:',i)
        v=v[:i]+"""    from reduced17 import reduced17
    c = init_norm(builder,norm[:6],norm[6:],i12['delta'])
    child = reduced17(builder,c)
"""+v[j:]
        i=v.index('    c = init_norm(',v.index('child_mask = builder.alloc_bits'))
        j=v.index('    phase_inverse_six(',i)
        z.write_text(v[:i]+v[j:])
        z=root/'trace_scan.py';v=z.read_text()
        i=v.index('emits,closes,checks=');print(v[i:i+190])
        v=v.replace('emits,closes,checks=plan()','emits,closes,checks=plan(lanes=25)').replace('alloc_qubits(14)','alloc_qubits(25)').replace('==255','==420').replace('quantum_helpers=24','quantum_helpers=35')
        z.write_text(v)
def features(env,q,cnt):
    sys.path.insert(0,str(W))
    import phase17_component,quotient_phase62
    def phase17(b,x,y):
        cnt['phase17']+=1
        phase17_component.phase_trace_quotient_six(b,x,y)
    quotient_phase62.phase_trace_quotient_six=phase17
    if q==889:return
    import return_pass,nested_norm_inverse as nn,tower_inverse as t,neon_kernels as nk,reduced17,phase6,multi_qphase
    def stream(b,u,pairs,constant=None,scalar=None,delta=2048,negative=False):
        allc=b.num_allocated_qubits==864
        cnt['stream173' if allc else 'stream179']+=1
        return r2_stream.stream_wide(b,u,pairs,constant,scalar,delta,negative,allc)
    return_pass.stream=stream
    # Match the full inverse_twelve_deferred ABI, including tower masks.
    import inverse17
    import inspect
    ns=dict(vars(inverse17),fresh17=reduced17.reduced17)
    exec(inspect.getsource(inverse17.fresh57),ns)
    def fresh(b,x):
        assert b.num_allocated_qubits<=878
        z=ns['fresh57'](b,x)
        t.apply_inplace_linear(b,x,t.quadratic_basis(12)['to_tower'])
        m=b.alloc_bits(12);b.hmr(x,m);b.swap(x,z);b.free(z)
        cnt['deferred57']+=1
        return [m[:6],m[6:]]
    nn.inverse_twelve_deferred=fresh
    # Direct GF24 inverses also go through the 13-helper dispatch by name.
    import lift64
    lift64.inverse12=fresh
    def replacement(b,x,targets,base,negative=False,inverse_mask=None):
        assert not negative
        powers=[p for v,m,p in targets];cnt['phasepowers'+str(powers)]+=1
        # Move inverse Frobenius onto the target. Transpose the forward
        # Frobenius onto the classical mask. All frames are then common.
        from quantum_reciprocal import xor_linear
        from field_tensor import invert_binary_columns
        y=[];moves=[];F=km.GF2Field(12)
        for word,m,p in targets:
            assert p>0 and not p&(p-1)
            if p==1:y.append((word,m));continue
            columns=[F.pow(1<<j,p)for j in range(12)]
            rows=t.rows_from_columns(columns)
            mapped=b.alloc_bits(12);b.bit_store(mapped,False)
            xor_linear(b,m,mapped,rows)
            t.apply_inplace_linear(b,word,invert_binary_columns(columns))
            moves.append((word,mapped,rows));y.append((word,mapped))
        cnt['phase59']+=1
        # multi_qphase consumes the inverse mask. The #53 caller owns it.
        old=None
        if inverse_mask is not None:
            old=b.alloc_bits(12);b.bit_store(old,False);b.cx(inverse_mask,old)
        multi_qphase.emit(b,x,y,old)
        for word,mapped,rows in reversed(moves):
            t.apply_inplace_linear(b,word,rows);b.free(mapped)
    phase6.phase=replacement
def run(root,q):
    f=root/'stack/code/component.py'
    s=f.read_text(encoding='utf8')
    s=s[:s.index('b.complete()')]
    s=s.replace('close_sources=source_cache.activate(ROOT)','close_sources=lambda:None').replace('V7.configure()','setup(V7,ROOT)')
    s=s.replace('S = [b.create_quantum_register','features(globals(),probe_q,cnt)\nS = [b.create_quantum_register',1)
    sys.argv=['r2_probe_'+str(q)+'.py','--src',str(root/'stack/conf_build'),'--out',str(root/'stack'),'fullnp']
    os.environ['WIDTH']=str(q)
    km.CircuitBuilder=Meter
    env=dict(__file__=str(f),__name__='diagnostic',setup=project.setup,features=features,probe_q=q,cnt=Counter())
    old=atexit.register;atexit.register=lambda f,*a,**kw:None
    try:exec(compile(s,str(f),'exec'),env)
    finally:atexit.register=old
    b=env['b'].b;assert b.depth==0 and b.num_allocated_qubits==840
    tags={x['stage']:y['T']-x['T'] for x,y in zip(b.tags,b.tags[1:]+[dict(T=b.total)])}
    result=dict(Q=b.Q,static=b.total,guarded=b.tcond,stage=tags,census=env['cnt'],phase6=env['phase6'].calls,B=b.B)
    result['bindings']=dict(wave3=dict(env['wave3'].counts),core=dict(env['fusion_core'].counts))
    result['allocation']=env['b'].stages
    print({k:v for k,v in result.items() if k!='allocation'});dump(f'probe_{q}.json',result);dump(f'probe_mem_{q}.json',dict(peak=check()))
    assert b.Q==q and tags['chien']=={889:44031,900:43866}[q]
if __name__=='__main__':
    q=int(sys.argv[1]);assert q in (889,900)
    with tempfile.TemporaryDirectory(dir=BASE,prefix='r2probe-')as tmp:
        root=Path(tmp).resolve()
        assert root.parent==BASE and root.name.startswith('r2probe-')
        try:project.unpack(root);code(root,q);run(root,q)
        finally:os.chdir(BASE)
