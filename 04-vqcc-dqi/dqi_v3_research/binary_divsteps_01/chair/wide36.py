# SPDX-License-Identifier: Apache-2.0
"""Compile the live row transformations to CX, CCX, HMR and conditional CZ.
All gate inputs and targets are explicitly disjoint. No circuit emission."""
from retire36 import *
import importlib.util,types,ast
import numpy as np
def local(name,p,key):
    assert sha(p)==key
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
g=local('g36',LAB/'s3_chien_s2_council_01/neon_walk/check.py','09609bb736d721e6e1a3ef7f262cb775473d58effd69696c09e2a50ba74dde58')
P=local('p36',LAB/'free_width_arch_30/neon_bridge/check.py','1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d')
def lift():
    a=LAB/'source76/neon_kernels.py'
    assert sha(a)=='c5839462245f1a58907ad8d6ca8a241b0116f872184938b8499ece616480321e'
    body=ast.parse(a.read_text(encoding='utf-8-sig'))
    keep={'_gf4_mul','_gf4_pow','_complete_invertible_basis','_solve_gf2_system','_build_gf4_group_lift','gf64_lift_data'}
    body.body=[node for node in body.body if isinstance(node,ast.FunctionDef) and node.name in keep]
    assert len(body.body)==len(keep)
    for node in body.body:
        node.body=[k for k in node.body if not isinstance(k,ast.ImportFrom)]
    ns=dict(cache=cache,F6=types.SimpleNamespace(mul=fm),invert_binary_columns=g.invert_cols,
            rows_from_columns=g.rows_from_cols,apply_linear=g.apply_rows)
    exec(compile(body,str(a),'exec'),ns)
    h=ns['gf64_lift_data']()
    assert h['raw_rank']==5 and len(h['norm_terms_r'])==15 and len(h['pair_terms'])==25
    return h
def mapping(s,regs,rows):
    assert len(regs)==len(rows)
    s.apply_linear(regs,g.cx_ops_for_rows(rows))
def advance(s,q,step,flip=False,later=None):
    a=step['a'];b=step['b'];m=len(q);top=1<<m
    post=step['update']
    if step['append']:
        assert len(post)==m+1
        L=extend([a,b],[1<<i for i in range(m)])
        mapping(s,q,L)
        q.append(s.alloc(1));s.ccx(q[0],q[1],q[-1]);L.append(top)
    else:
        L=extend([a,b],post)
        assert len(L)==len(post)==m
        mapping(s,q,[v&(top-1) for v in L])
        hits=[q[i] for i,v in enumerate(L) if v&top]
        assert hits and not(set(q[:2])&set(hits))
        for t in hits[1:]:s.cx(hits[0],t)
        s.ccx(q[0],q[1],hits[0])
        for t in reversed(hits[1:]):s.cx(hits[0],t)
    d=matrix(L)
    mapping(s,q,[solve(d,t) for t in post])
    for j0,cost in reversed(list(enumerate(step['erase']))):
        j=q.pop()
        if flip:s.x(j);flip=False
        ids=s.hmr(j)
        for k,r in enumerate(q):
            if (cost>>k)&1:s.pay_z(ids[0],r)
        for k,(r,t) in enumerate(combinations(q,2),len(q)):
            if (cost>>k)&1:s.pay_cz(ids[0],r,t)
        assert cost.bit_length()<=len(q)*(len(q)+1)//2
        debt=step.get('later',[0]*len(step['erase']))[j0]
        if debt:
            assert later is not None
            later.append((ids[0],debt))
        else:s.settle(ids)
def compile_wide():
    w=read(ROOT/'receipts/shortened.json')['VERIFIED']['candidates'][0]
    assert w['ix']==39
    q=witnesses()[w['ix']]
    _,n,plan=schedule_candidate(q,16,False,X)
    assert n==len(plan)==14
    return plan
def inv14(s,src,plan,damage=False):
    start=s.t_count();live=s.live
    q=list(src);assert len(q)==6
    for step in plan:advance(s,q,step,damage)
    assert len(q)==12 and s.t_count()-start==14
    assert s.live==live+6
    # Output ordering of the chosen row space is Y then X.
    assert q[:6]==src
    s.swap(q[:6],q[6:])
    return q[6:]
def planes(x,count):
    return [int.from_bytes(np.packbits((x>>i)&1,bitorder='little').tobytes(),'little') for i in range(count)]
def core(plan):
    s=g.ExactGateSim(list(X),64,10,6)
    y=inv14(s,list(range(6)),plan)
    assert s.v[:6]==X and [s.v[i] for i in y]==Y
    assert s.peak==16 and s.live==12 and not s.hmr_targets and s.phase==0
    assert all(not s.v[k] for k in s.spare)
    v=dict(inputs=64,peak=s.peak,paid=s.hmr_checked_lanes,held=s.live,op=dict(s.ops))
    s=g.ExactGateSim(list(X),64,10,6)
    try:inv14(s,list(range(6)),plan,True)
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e)
        v['negative']=str(e)
    else:raise AssertionError
    return v
def fresh54(s,x,plan,h):
    live=s.live;old=s.t_count()
    basis=g.quad_basis(12);delta=basis['delta']
    s.apply_linear(x,basis['to_ops'])
    tmp=s.alloc(11);n=tmp[:6];a=x[:6];b=x[6:]
    for r,cols in zip([a,b],g.norm_cols(6,delta)):s.xor_linear_cols(r,n,cols)
    s.emit_mixed(x,tmp,h['norm_terms_r'])
    z=inv14(s,n,plan)
    s.erase_norm_hmr(a,b,n,delta,6)
    o=tmp[6:]+s.alloc(7)
    mapping(s,o,h['M_rows'])
    s.xor_linear_cols(a,o,h['lin_a_cols']);s.xor_linear_cols(b,o,h['lin_b_cols'])
    s.emit_mixed(x+z,o,h['pair_terms'])
    for j,k in zip(o[6:],o[:6]):s.cx(j,k)
    s.erase_norm_hmr(o[:6],o[6:],z,delta,6)
    s.apply_linear(o,basis['from_ops']);s.apply_linear(x,basis['from_ops'])
    assert s.live==live+12 and s.t_count()==old+54 and not s.hmr_targets
    return o
def test(values,plan,h):
    n=len(values);src=planes(values,12)
    s=g.ExactGateSim(src,n,21,12)
    dest=fresh54(s,list(range(12)),plan,h)
    assert s.v[:12]==src and [s.v[i] for i in dest]==planes(P.INV[values],12)
    assert s.phase==0 and s.live==24 and not s.hmr_targets
    assert s.peak==33 and s.next_mid*n==s.hmr_checked_lanes
    assert all(not s.v[k] for k in s.spare)
    return dict(rows=n,T=s.t_count(),live_in=12,live_out=s.live,local_peak=s.peak,helpers=s.peak-12,
       HMR=s.next_mid,mask_shot_pairs=s.hmr_checked_lanes,ops=dict(s.ops),errors=0,
       digest_input=hashlib.sha256(values.astype('<u2').tobytes()).hexdigest())
def weighted(fast):
    q=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    vals=[];stats={}
    for name,x in [('weighted',q[:2048 if fast else 102400,:70]),('historical',q[102400:102414,:70]),('directed',q[102414:,:70])]:
        v=[]
        for j in range(0,len(x),2048):
            reason,d,n,_,_=P.run_76_batch(x[j:j+2048].T.astype(np.int32))
            ok=[i for i,r in enumerate(reason) if not r]
            v.append(P.SQRT[d[-1,ok]])
        arr=np.hstack(v)
        stats[name]=dict(seen=len(x),admitted=len(arr),zero=int((arr==0).sum()))
        vals.append(arr)
    return np.hstack(vals),stats
if __name__=='__main__':
    plan=compile_wide()
    a=core(plan);print('VERIFIED core',a,flush=True)
    data=lift()
    full=test(np.arange(4096,dtype=np.int32),plan,data);print('VERIFIED exhaustive',full,flush=True)
    values,groups=weighted('--fast' in sys.argv)
    actual=test(values,plan,data)
    print('VERIFIED weighted port',actual,groups,flush=True)
    save('wide',dict(core=a,full=full,port=actual,groups=groups,plan=plan),
         scope='Isolated fresh inverse with source preserved. The real sample uses the square root of the leading D word at the S3 interface. Other call contracts, exceptional hooks and full program not tested.')
