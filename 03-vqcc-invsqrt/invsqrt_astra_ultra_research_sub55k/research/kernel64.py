# SPDX-License-Identifier: Apache-2.0
"""Zero-overlap restart of #64's unbundled direct divisions. Only the two
audited function definitions are imported, with a pinned digest. The body of
the predecessor (DLLs, estimates and 10k prefix tests) is never executed."""
from frontier64 import *
from core import Tape,K,ONE,NW,plus,row
from front import front_start
import ast,io,kickmix as km
def import_kernels():
    path=BASE.parent/'invsqrt_neon64_dd7_f23_q36/tmp/proto_div12_dd7_opt.py'
    assert sha(path)=='e6175cebb12e0f9fed2fd24273b953e0aa6e2283791b85c199378e2406d8647f'
    root=ast.parse(path.read_text(encoding='utf-8-sig'))
    funcs=[v for v in root.body if isinstance(v,ast.FunctionDef) and v.name in ('div1_dd_opt','div2_dd_opt')]
    assert len(funcs)==2
    env=dict(Tape=Tape,K=K,ONE=ONE,NW=NW,plus=plus,row=row)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),'exec'),env)
    return env['div1_dd_opt'],env['div2_dd_opt']
def emit(c,ops):
    import copy
    z=copy.copy(c);z.ops=ops
    kmx=K.kmx_text(z,range(22))
    obj=km.Circuit(kmx)
    buf=io.BytesIO();obj.to_file(buf,format='kmb');b=buf.getvalue()
    c0=km.Circuit.from_file(io.BytesIO(b),format='kmb')
    assert obj==c0
    return c0,dict(n=len(obj),q=obj.num_qubits,kmb=digest(b),kmx=digest(kmx.encode()),bytes=len(b),expected=c.toffolis_exp(ops))
def pair(full=0):
    d1,d2=import_kernels()
    c=Tape(36);c.variant='root'
    if full:
        F,delta,v=front_start(c)
    else:
        F=c.alloc(4);delta=list(range(15));v=list(range(15,22))
    D=d1(c,delta,v);mid=len(c.ops)
    if full<2:
        # Project the two arithmetic blocks alone. One scale bit comes back
        # at the same interface where it was loaned, initialized to zero.
        assert not full
        c.free_([F[3]])
    P=d2(c,D,v)
    inv2=c.rev(c.ops[mid:])
    if not full:c.reclaim([F[3]])
    inv1=c.rev(c.ops[:mid])
    opgroups=[c.ops[:mid],c.ops[mid:],inv2,inv1]
    chunks0=[emit(c,ops) for ops in opgroups]
    whole,doc=emit(c,sum(opgroups,[]))
    return c,D,P,chunks0,whole,doc
def unpack(sim,q,signed=True):
    a=sim.read_across_shots([km.q(w) for w in q]).astype(I)
    w=1<<np.arange(len(q),dtype=I)
    if signed:w[-1]*=-1
    return w@a
def test():
    c,D,P,mids,whole,doc=pair()
    print('Kernels',[(k['n'],k['expected'])for f,k in mids],doc,flush=True)
    total=0;bad=Counter()
    for x in chunks(16384):
        _,_,q,r=M.norm_root(x)
        bits=(r&32767)|((q&127)<<15)
        d,a=signed(q,r,5,6);p,b=signed(q,d,1,9,True)
        bad['D_wrap']+=a;bad['P_wrap']+=b
        s=km.Simulator(batch_size=len(x),seed=269301+int(x[0]),debug_print=False,counting_operations=True)
        s.clear_for_shot();ins=official().to_bits(bits.astype(U),22);s.write_across_shots([km.q(w) for w in range(22)],ins)
        for i,(piece,tally) in enumerate(mids):
            s.do(piece)
            if i==0:bad['D_disagreements']+=int(np.sum(unpack(s,D)!=d))
            if i==1:bad['P_disagreements']+=int(np.sum(unpack(s,P)!=p))
            if i==2:bad['restored_D_disagreements']+=int(np.sum(unpack(s,D)!=d))
        bad['changed_start']+=int(np.sum((s.read_across_shots([km.q(w) for w in range(22)])!=ins).any(axis=0)))
        bad['dirty']+=int(np.sum(s.read_across_shots([km.q(w) for w in range(22,36)]).any(axis=0)))
        theta=np.fromiter((official().half_turns_to_units(s.read_shot_phase(i)) for i in range(len(x))),U,len(x))
        bad['unpaid_phase']+=np.count_nonzero(theta)
        total+=int(s.operation_statistics().num_toffoli_like)
        if int(x[0])==1:print('first',bad,flush=True)
    print(bad,total/N)
    write('dd64_kernel',dict(rows=N,status='FAIL' if sum(bad.values()) else 'PASS',disagreements=bad,all=doc,parts=[t for _,t in mids],
       sampled_products=total/N,inputs='root-centred delta and q on every legal x. Four reserved lines until the DIV2 boundary. No k saturation, output phase or HO.'))
if __name__=='__main__':
    from collections import Counter
    test()
