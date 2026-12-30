# SPDX-License-Identifier: Apache-2.0
"""#160 compressed-table compiler built on Apache #153 and #112 paired planes."""
from start import *
from mapping import address
sys.modules['guard153']=g
g.DIR_143=a
sys.path.insert(1,str(w.parent/'chem_v10_153_neon_b79_compiler_v153_and_batched_cczif'))
from cache160 import compile_cache89_153,solve_l7_pairs_best,eng112
from batched_cczif_153 import Emit153
from verify136 import decode_kmb,serialize_ops,prove_symbolic,verify_family_64shot
from native import Lin,pack,each,dot
from emit import profiles,omit,compile_47_v10
import gc
cap()
def monomials(e,nbits,offset,stack):
    masks={0:1<<128}
    for j in range(1,1<<nbits):
        if j&(j-1):
            u,v=masks[j&(j-1)],masks[j&-j]
            t=e.scratch(u,v,'monomial')
            stack.append((t,u,v));masks[j]=1<<t
        else:masks[j]=1<<(offset+j.bit_length()-1)
    return Lin((pack((np.arange(1<<nbits)&j)==j),m) for j,m in masks.items())
def inner(x,y,k,kind):
    if k==10 and kind in ('B0_car5','B1_dense_car5'):
        raw,meta,vmode=compile_cache89_153(x,y,mode='strict' if not x.any() else 'planted',max_ccz=0,use_batched_cczif=False,seed=160)
        q,ops=decode_kmb(raw);return ops,meta
    # Truth-table tensor with constant, pure high and pure low parts removed.
    # A product (F+b)(G+a) supplies two mixed terms. Fold FG and ab into linear fanouts.
    l=4 if k==10 else (3 if k==9 else 2)
    X,fan,hi,lo=eng112.tensor(x^y,1<<l)
    if l==3 and len(fan)==30:pairs,dt=solve_l7_pairs_best(X[:,1:],fan,seed=160,dt_targets=[20,18,16],plane84_tries=1,plane84_bw=5)
    elif l<=3:pairs=eng112.planes(X[:,1:],fan,160,14 if len(fan)>20 else 8,tries=1,width=5)
    else:
        pairs=[]
        for j,o in enumerate(fan):
            col=X[:,1:,j]
            # Factor across nonzero low coordinates. The omitted parities in L12 lower the rank.
            low=np.unpackbits(np.arange(16,dtype='u1')[:,None],bitorder='little',axis=1)[:,:4]
            mon=np.array([((np.arange(16)&i)==i) for i in range(1,16)],'u1')[:,1:]
            from compile_table import _gf2_solve_mat
            coeff=_gf2_solve_mat(mon.T,col.T)
            terms=[(pack(mon[i]),pack(row)) for i,row in enumerate(coeff) if row.any()]
            if len(terms)%2:terms.append((0,0))
            for (p,F1),(q,G1) in zip(terms[::2],terms[1::2]):pairs.append((o,p,q,F1,G1))
    e=Emit153(ns=11);stack=[]
    h=monomials(e,k-l,l,stack);low=monomials(e,l,0,stack)
    for o,p,q,f1,g1 in pairs:
        e.gate(h.solve(f1)^low.solve(q<<1),h.solve(g1)^low.solve(p<<1),o<<11,'writes')
        for bit in each(o):hi[bit]^=f1&g1;lo[bit]^=(p&q)<<1
    for bit,(v,u) in enumerate(zip(hi,lo)):
        e.lin(h.solve(v)^low.solve(u)^((v&1)<<128),1<<bit)
    for t,u,v in reversed(stack):e.undo(t,u,v)
    assert len(e.free)==82
    return e.ops,dict(engine='160-planes153',rank=len(fan),low_bits=l,stats=e.stats)
def check(key,ops,x,y,extra):
    raw=serialize_ops(ops);nq,recovered=decode_kmb(raw)
    assert ops==recovered and nq<=128 and not any(op[0] in ('CCZ','Z_POW') for op in ops)
    def prove(ops,t=y):prove_symbolic(ops,nq,x,t,mode='trajectory')
    prove(ops)
    rejects=[]
    def reject(k,bad,t=y):
        try:prove(bad,t)
        except (ValueError,AssertionError,IndexError):rejects.append(k);return True
        return False
    for op in [('X',0),('X',11),('X',45),('X',nq-1),('CX',11,12),('Z_POW',0,.5),('HMR',11,0),('Z',0,0)]:
        assert reject(str(op),ops+[op])
    for tag in ('CCX','HMR','CZ'):
        assert any(reject('remove '+tag+' '+str(i),ops[:i]+ops[i+1:]) for i,p in enumerate(ops) if p[0]==tag)
    bad=y.copy();bad[-1,-1]^=1
    assert reject('last word',ops,bad) and len(rejects)>=11
    Path('kmb/'+key+'.kmb').write_bytes(raw)
    np.savez('fixtures/'+key+'.npz',prev=x,nxt=y)
    rec=dict(key=key,ccx=sum(op[0]=='CCX' for op in ops),qubits=nq,mutations=rejects,sha256=g.sha256_bytes(raw),extra=extra)
    print(key,rec['ccx'],nq,cap(),flush=True)
    return raw,rec
def verify(tag,details,parts,words):
    table=np.hstack(words)
    fam=verify_family_64shot(parts,table,salt_prefix='160-'+tag,repeats=16)
    assert fam['verified'] and fam['shots_per_addr_per_dir']==64 and fam['max_qubits']<=128
    assert not any(fam[k] for k in ['word_errors','phase_errors','scratch_errors','selection_errors','z_pow','total_ccz_if'])
    assert fam['expected_one_way_pass']==fam['observed_mean_one_way_pass']
    for rec,v in zip(details,fam['records'],strict=True):
        assert v['ccx']==rec['ccx'] and v['sha256']==rec['sha256']
    g.safe_dump_json(f'proofs/{tag}.json',dict(official=fam,details=details,peak=cap()))
    print('RECOVERED',tag,fam['seconds'],fam['expected_one_way_pass'],cap(),flush=True)
def build(k,A,full=False):
    K=1<<k;tag=f'k{k}_A{A}'+('_family' if full else '')
    if Path('proofs/'+tag+'.json').exists():return
    rng=np.random.default_rng(K+160+int(full));idx,ops=address(K,A)
    assert len(set(idx))==K
    wrap=[('CX',j,i) for j,i in ops]
    car=rng.integers(2,size=(K//16,5),dtype='u1')[np.arange(K)//16]
    prev=np.zeros((K,5),'u1')
    details=[];parts=[];words=[]
    def append(kind,y):
        nonlocal prev
        innerops,meta=inner(prev,y,k,kind)
        assert not any(i in range(k,11) for op in innerops for i in (op[1:-1] if op[0] in ('HMR','CZ','Z','NEG') else op[1:]))
        raw,info=check(tag+'_'+str(len(parts))+'_'+kind,wrap+innerops+wrap[::-1],prev[idx],y[idx],dict(kind=kind,pre=ops,wrapper_ccx=0,inner=meta))
        parts.append(raw);words.append(y[idx]);details.append(info);prev=y
    for i in range(15 if full else 2):
        t=rng.integers(64,size=(K,5),dtype='u1')
        append('B0_car5' if i==0 else 'B1_dense_car5',t|(((t>>5)^car)<<6))
    if not full and k>7:
        # Prepare a pure-high m16 endpoint via a separate strict loader. Then two linked m16 transitions.
        mask=((1<<np.array(profiles[16]))-1).astype('u1')
        h=rng.integers(64,size=(K//16,5),dtype='u1')[np.arange(K)//16]&mask
        t=(rng.integers(64,size=(K,5),dtype='u1')&~mask)|h
        mid=t|(((t>>5)^car)<<6)
        append('B1_dense_car5',mid)
        for L in (15,12):
            d=rng.integers(64,size=(K,5),dtype='u1')&~mask;d|=(d>>5)<<6
            for i in omit[L]:
                ix=np.array([j for j in range(i) if i&j==j])
                rows=np.arange(i,K,16);d[rows]=np.bitwise_xor.reduce(d[rows[:,None]-i+ix],axis=1)
            assert len(eng112.tensor(d,16)[1])==16
            append(f'L{L}_m16',prev^d)
    verify(tag,details,parts,words)
    gc.collect()
if __name__=='__main__':
    for job in sys.argv[1:]:
        k,A,full=map(int,job.split('_'));build(k,A,full)

