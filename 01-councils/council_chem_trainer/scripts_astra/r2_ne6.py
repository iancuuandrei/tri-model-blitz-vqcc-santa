"""Dry planning experiment for the *separate* 20% structural fixture. No binary format, bytes or files.
Load only numerical functions from the local Apache-2.0 Neon #6 solver and its CPU library.
Intercept builder.add with simultaneous endpoint and phase simulation; never record a circuit."""
from r2_price import *
import ctypes,math,re
from collections import Counter
import contextlib,io
def src(name):
    return (NE6/name).read_text(encoding='utf-8-sig')
def initial(relaxed=False):
    env=dict(np=np,math=math,ctypes=ctypes,time=time)
    chosen(NE6/'test_full_2slice_involution.py',['gf2_rref','gf2_rank','gf2_solve','gf2_nullspace'],env)
    chosen(NE6/'test_end_to_end_peel.py',['compute_dead_mask','int_span','int_solve','int_kernel','int_perp','int_mul_basis','odd_par','pack_u128_arr'],env)
    cb=next(t for t in ast.parse(src('kmb_io.py')).body if isinstance(t,ast.ClassDef) and t.name=='CircuitBuilder')
    exec(compile(ast.Module(body=[cb],type_ignores=[]),'ops_math','exec'),env)
    class Both(env['CircuitBuilder']):
        def __init__(self,a,b):
            def pack(v):
                return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
            self.next_bit=0;self.ev={};self.count=Counter();self.width=46
            n=len(a)
            def vals(A,B):
                v=np.vstack((A,B))
                return [pack((np.tile(np.arange(n),2)>>i)&1) for i in range(11)]+[pack((v[:,i]>>j)&1) for i in range(5) for j in range(7)]+[0]*82
            self.state=vals(a,b);self.want=vals(b,a);self.mask=(1<<(2*n))-1
        def add(self,name,*args):
            v=self.state;a=list(map(int,args));self.count[name]+=1
            qq=a if name in ('X','CX','CCX') else a[:-1]
            assert len(qq)==len(set(qq)) and all(0<=j<128 for j in qq)
            self.width=max([self.width]+[q+1 for q in qq])
            if name=='X':v[a[0]]^=self.mask
            elif name=='CX':v[a[1]]^=v[a[0]]
            elif name=='CCX':v[a[2]]^=v[a[0]]&v[a[1]]
            elif name=='HMR':
                assert a[1] not in self.ev
                self.ev[a[1]]=v[a[0]];v[a[0]]=0
            elif name=='NEG':self.ev[a[0]]^=self.mask
            elif name=='Z':self.ev[a[1]]^=v[a[0]]
            elif name=='CZ':self.ev[a[2]]^=v[a[0]]&v[a[1]]
            else:raise ValueError(name)
        def done(self):
            assert not any(self.ev.values()),'phase error'
            assert self.state==self.want,'endpoint error'
            return dict(nq=self.width,ccx=self.count['CCX'],hmr=len(self.ev),ops=sum(self.count.values()))
    env['Both']=Both
    for name in ['compiler_47.py','compiler_38.py']:
        source=src(name);head=source[:source.index('if __name__')]
        head=head.replace('cb = CircuitBuilder()',('cb = Both(aw_work[:,5*(k_b-1):5*k_b],aw_work[:,5*k_b:5*k_b+5])' if name=='compiler_47.py' else 'cb = Both(prev_5,next_5)'))
        head=head.replace('raw_bytes = encode_kmb(cb.ops)','raw_bytes = None')
        if relaxed and name=='compiler_38.py':
            assert 'd_target_list=(20, 18, 17)' in head
            head=head.replace('d_target_list=(20, 18, 17)','d_target_list=(12,)')
        head=re.sub('stats = verify_kmb_symbolic[^\\n]*','stats = cb.done()',head)
        assert not re.search(r'\b(encode_kmb|verify_kmb_symbolic)\(',head)
        body=[z for z in ast.parse(head).body if isinstance(z,(ast.FunctionDef,ast.Assign))]
        if 'lib' in env:
            body=[z for z in body if not isinstance(z,ast.Assign) or ast.unparse(z.targets[0])!='lib']
        for z in body:
            if isinstance(z,ast.Assign):assert ast.unparse(z.targets[0]).split('.')[0] in ('lib','DLL_PATH')
        exec(compile(ast.Module(body=body,type_ignores=[]),name,'exec'),env)
    return env
def gauge(q,E):
    sg=np.zeros((len(q),76),int);a=q.astype(int).copy();addr=np.arange(len(q))
    for j in reversed(range(75)):
        p,c=E[j];t=(3,5,6,9,10)[j%5];tag=((addr&t)==t).astype(int)
        v=(a[:,j]*(1-2*(sg[:,p]^sg[:,c]))+64*sg[:,p])%128
        sg[:,p]=(v>>6)^((v>>5)&1)^tag
        a[:,j]=v^(sg[:,p]<<6)
    return a
if __name__=='__main__':
    assert __debug__
    relaxed='--relaxed' in sys.argv
    env=initial(relaxed);z=np.load(HERE/'r2_words76_20.npz');E=z['edges']
    q=gauge(z['words'],E)
    dead=env['compute_dead_mask'](q,E);src0=q.copy()
    # Do not let a compiler mutation of an upstream word affect a previously checked transition.
    dead[:]=False
    res={}
    for t in map(int,[j for j in sys.argv[1:] if j!='--relaxed']):
        tic=time.process_time();last='';stats=None
        if t in followers:
            # One prespecified plan per trial, independent of any previous numerical table.
            plans=[([7,6,6,5],'s2_min4'),([7,6,7,4],'s2_high'),([7,8,6,3],'s1_top')]
            for count,(plan,mode) in enumerate(plans):
                hint=dict(peel=[15,7],plan=plan,mode=mode,seed=42+7*t+131*count)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        _,stats=env['compile_47_batch'](q,t,dead,scalar_hint=hint)
                    break
                except (AssertionError,ValueError) as ex:last=str(ex)
                if time.process_time()-tic>45:break
        else:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    _,stats=env['compile_38_batch'](q,t)
            except (AssertionError,ValueError) as ex:last=str(ex)
        assert np.array_equal(q,src0)
        res[t]=dict(status='checked' if stats else 'unresolved',stats=stats,reason=None if stats else last,cpu=time.process_time()-tic)
        print(t,res[t],peak(),flush=True)
        save('r2_ne6_retry.json' if relaxed else 'r2_ne6.json',dict(data=res,peak=peak(),dll_sha=sha(NE6/'involution_engine.dll')))
