"""Assemble the reversible DD, folded main division and V3 phase circuit. Apache-2.0."""
import os,sys,math,json,time
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',C1MIX='1',KEEP_Y6='1')
import numpy as np
from h1_bit7_q36 import st_h1,retire,correction,ROOT,K,apply_c1_patches
from div12_dd_q36 import build_dd_to_p19
from main_m7_q36_v3 import st_main_m7_q36_v3,load_main_progs_v2
from end_m7_q36_v3 import st_end_m7_q36_v3
from bool_opt import prep_opt_prog,emit_prog_opt,emit_prog_hmr_erase

def recover(c,s,v,reg,target,pr):
    ins=[(v if nm[0]=='v' else reg)[int(nm[1:])] for nm in pr['inputs']]
    dirty=[w for w in reg+v if w not in ins]
    t=c.alloc(1)[0]
    emit_prog_opt(c,pr,ins,t,dirty)
    a=c.and_compute(s[0],s[1]);b=c.and_compute(a,s[2])
    c.ccx(t,b,target)
    c.and_erase(a,s[2],b);c.and_erase(s[0],s[1],a)
    emit_prog_hmr_erase(c,pr,ins,t,dirty)
def programs(folder):
    progs=load_main_progs_v2()
    for file in sorted(Path(folder).glob('*.json')):
        raw=json.loads(file.read_text())
        pr=prep_opt_prog(raw,len(raw['inputs']));pr['inputs']=raw['inputs']
        progs[file.stem]=pr
    return progs
def build(cfg,nets,out,check=True):
    apply_c1_patches()
    pr=programs(nets)
    if (ROOT/'legal_p.bin').exists():
        P=np.flatnonzero(np.unpackbits(np.fromfile(ROOT/'legal_p.bin',dtype='u1'),bitorder='little'))-(1<<18)
    else:
        P=np.unique(np.load(ROOT/'frontend_5.npz')['P'])
    def f8(c,s,v,D,w):recover(c,s,v,D,w,pr['f8_div2'])
    c,X,v,(s,f9),P19=build_dd_to_p19(F1=5,cap=36,f8_fold_cb=f8)
    def cost(label):
        a=c.toffolis_exp(c.ops)
        b=c.toffolis_exp(K.Circ.mirror_blocks(c.ops,c.blocks))
        print(label,'peak/live',c.peak,c.live,'cumulative',a,b,a+b,flush=True)
        return a+b
    fe=cost('front')
    U=st_h1(c,P19,v,s,f9,cfg,P)
    c.tag('F9')
    c.cx(f9,U[0])
    retire(c,[f9],lambda:recover(c,s,v,U,f9,pr['f9_ho']))
    hcost=cost('H1')
    c.tag('MAIN_V3')
    fld=st_main_m7_q36_v3(c,U,v,s,pr)
    main=cost('MAIN')
    forward=list(c.ops)
    undo=K.Circ.mirror_blocks(forward,c.blocks)
    c.tag('END_V3')
    spec=cfg['spec']
    st_end_m7_q36_v3(c,fld,v,s,spec['angles'],pr,use_32r=spec['n']==32,astra_comp=True)
    endcost=c.toffolis_exp(c.ops[len(forward):])
    c.tag('MIRROR');c.ops.extend(undo)
    stats=dict(peak=c.peak,width=c.next,front=fe,h1_inc_f9=hcost-fe,main=main-hcost,end=endcost,expected=c.toffolis_exp(),ops=len(c.ops))
    print(stats,flush=True)
    print(c.stage_counts(),flush=True)
    assert c.next<=36 and c.peak<=36
    if check:
        xs=np.unique(np.r_[np.arange(1,257),np.arange(257,3133453,1723),[spec['worst']]]).astype('i8')
        targets=[math.isqrt((1<<130)//int(x)) for x in xs]
        gt=np.array([((i+1)>>1)&((1<<64)-1) for i in targets],'u8')
        tol=np.array([i>>25 for i in targets],'i8')
        for seed in (7,42):
            sim=K.Sim(len(xs),c.next,seed=seed)
            sim.set_word(X,xs)
            init=sim.q.copy()
            sim.run(c.ops)
            err=(sim.ang+(sim.sign.astype('u8')<<np.uint64(63))-gt).view('i8')
            bad=np.flatnonzero(np.abs(err)>tol)
            print('K.Sim',seed,len(xs),'restore errors',np.sum(sim.q!=init),'phase errors',len(bad),'max ratio',np.max(np.abs(err)/tol),flush=True)
            print(np.c_[xs[bad[:8]],err[bad[:8]],tol[bad[:8]]],flush=True)
            assert np.array_equal(sim.q,init) and not len(bad)
    text=K.kmx_text(c,X)
    Path(out+'.kmx').write_bytes(text.encode('ascii'))
    Path(out+'.stages.json').write_text(json.dumps(stats,indent=2))
    return c,X
if __name__=='__main__':
    build(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2],sys.argv[3])
