# SPDX-License-Identifier: Apache-2.0
"""Measured conjugate transition costs. Fresh #116 cores checked by formal replay.
No chemistry inputs. Only the strict fallback is an XOR oracle."""
from modshift_compile import *
import emit115
P116=S/'chem_v9_116_neon_repair_114_zeroccx_affine_banks'
def donor(h,K):
    if K==32:return h&31
    if K==48:return (32+(h&15)) if (h&48)==32 else h&31
    if K==64:return h&63
    if K==74:return h if h<74 else (64+h%32 if h%32<10 else h%64)
    raise ValueError(K)

def paired(w):
    return (w|((w&32)<<1)).astype('u1')

def core_fixture(A,K,r,offset=0):
    """Regenerate the original #116 random draws to identify the affine terms.
    Strip both high XOR masks. The base now obeys the exact donor identities."""
    H=(A+15)//16
    seed=11600+A+10*K+r+offset
    rng=np.random.default_rng(seed)
    if K==74:
        z=np.zeros((A,5),dtype='u1')
        p=paired(rng.integers(0,64,(K*16,5)))
        bits=rng.integers(0,2,(K*16,r))
        t=paired(sum(np.pad((bits[:,i:i+1]<<(i%6)),((0,0),(i//6,4-i//6))) for i in range(r)))
        ids=[16*donor(i//16,K)+i%16 for i in range(A)]
        p,t=p[ids],t[ids]
        # Randomize the physical output basis so that no lane avoids carry effects.
        U=np.eye(30,dtype='u1')
        for _ in range(250):
            i,j=rng.choice(30,2,replace=False)
            U[i]^=U[j]
        sr=emit115.compile_mixed(z,t,r,K=74,seed=120,tries=2,swaps=32,search=2)
        ops=kc.decode_kmb(sr.pop('kmb'))[-1]
        # Apply the invertible output basis map by elementary column transforms.
        post=[]
        for _ in range(180):
            i,j=map(int,rng.choice(30,2,replace=False))
            post.append(('CX',11+7*(i//6)+i%6,11+7*(j//6)+j%6))
            t[:,j//6]^=(((t[:,i//6]>>(i%6))&1)<<(j%6))
        t=paired(t&63)
        ops=list(reversed(ops[-5:]))+post[::-1]+ops[5:-5]+post+ops[-5:]
        x,y=p,p^t
        src=dict(engine='steer115',details=sr)
    else:
        def words(shape):return paired(rng.integers(0,64,size=shape))
        if r==30:
            x1,y1=words((76,5)),words((76,5))
            xb,yb=words((K,16,5)),words((K,16,5))
        else:
            P=np.zeros((r,30),dtype=int)
            P[:,:r]=np.eye(r,dtype=int)
            P[:,r:]=rng.integers(0,2,size=(r,30-r))
            def delta(n):
                b=(rng.integers(0,2,(n,r))@P)&1
                return paired(b.reshape(n,5,6)@(1<<np.arange(6)))
            x1=words((76,5)); y1=x1^delta(76)
            xb=words((K,16,5));yb=xb^delta(K*16).reshape(K,16,5)
        ids=[16*donor(i//16,K)+i%16 for i in range(A)]
        x,y=xb.reshape(-1,5)[ids],yb.reshape(-1,5)[ids]
        x[:76],y[:76]=x1,y1
        sys.path.insert(0,str(P116))
        import test2_compiler as base116
        # The mixed rank of some #116 prebuilt fixtures was r+1. Synthesize
        # fresh bases to keep the specified rank even at the h=4 boundary.
        if K==32:
            res=base116.compile_compact_38_k32(x,y,run_kickmix=False)
        elif K==48 or (K==64 and r in (24,30)):
            res=base116.compile_subalg_stream_38(x,y,K,run_kickmix=False)
        else:
            res=base116.compile_compact_47_k(x,y,K,run_kickmix=False)
        ops=kc.decode_kmb(res.pop('kmb'))[-1]
        src=dict(engine=res['engine'],source=str(P116/'test2_compiler.py'),source_sha256=sha((P116/'test2_compiler.py').read_bytes()))
    raw=kc.encode_kmb(ops)
    nq,nb,decoded=kc.decode_kmb(raw)
    symbolic(decoded,nq,nb,x,y,True,False)
    mix=np.unpackbits((x^y)[:,:,None],axis=-1,bitorder='little')[:,:,:7].reshape(A,35)
    a=np.arange(A)
    assert len(d._gf2_col_basis(mix^mix[a%16]^mix[16*(a//16)]^mix[0])[0])==r
    for v in (x,y):
        obs={}
        for i in range(76,A):
            key=16*donor(i//16,K)+i%16
            assert np.array_equal(obs.setdefault(key,v[i]),v[i])
    return ops,x,y,src|dict(raw_core_sha256=sha(raw),mixed_rank=r)

def benchmark(A,K,r):
    ops,x,y,src=core_fixture(A,K,r)
    path=ROOT/f'matrix/A{A}_K{K}_r{r}'
    path.mkdir(parents=True,exist_ok=True)
    np.savez(path/'bases.npz',prev=x,next=y)
    for b,mode in itertools.product((3,4,7),('affine','perbank')):
        a=alpha(A,b,mode)
        prev,nxt=shift(x,a,b),shift(y,a,b)
        assert np.array_equal(prev[:76],x[:76]) and np.array_equal(nxt[:76],y[:76])
        main,detail=compile_transition(ops,a,a,b)
        neg=(-a.astype(int))&((1<<b)-1)
        _,entry=alpha_layer(neg,b,'xor')
        raw=kc.encode_kmb(main)
        out=save(path/f'{mode}_b{b}.kmb',raw,prev,nxt,'conjugate',120000+K*100+r+b,
                source=src,components=detail,b=b,K=K,r=r,alpha_mode=mode,alpha_sha256=digest(a),
                forecast_entry_extra=entry['alpha'])
        assert out['ccx']==detail['core']+2*sum(detail['sub'].values())
        assert out['random_z_word_bit_errors']>0
        del main,raw
    print('done',A,K,r,peak(),peak_commit(),flush=True)
if __name__=='__main__':
    os.environ['COUNT_LIVE']='0'
    for A,K,r in itertools.product((1501,1588),(64,74,32,48),(16,20,30,24)):
        loc=ROOT/f'matrix/A{A}_K{K}_r{r}'
        if all((loc/f'{m}_b{b}.json').exists() and (loc/f'{m}_b{b}.kmb').exists() and
               sha((loc/f'{m}_b{b}.kmb').read_bytes())==json.loads((loc/f'{m}_b{b}.json').read_text())['sha256']
               for m in ('affine','perbank') for b in (3,4,7)):continue
        benchmark(A,K,r)
        gc.collect()
