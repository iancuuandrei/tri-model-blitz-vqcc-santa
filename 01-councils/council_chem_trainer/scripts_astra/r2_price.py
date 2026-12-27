"""No KMB generation. Boolean endpoint accounting for 1219 independent rows and a 1024-row prefix.
Extract only the original compiler's pure preparation function. Never import its historical data fixture."""
from codebook import *
import ast,sys
NE6=S/'chem_neon_xhigh_involution_sub195m'
followers=[2,3,4,6,8,9,10,12,13,14]
def chosen(src,names,env):
    code=ast.parse(src.read_text(encoding='utf-8-sig'))
    funcs=[x for x in code.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert len(funcs)==len(names)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'),env)
def preflight(q,edges,k):
    env=dict(np=np)
    chosen(NE6/'test_full_2slice_involution.py',['gf2_rref','gf2_rank','gf2_solve'],env)
    chosen(NE6/'compiler_47.py',['prepare_47_batch'],env)
    addr=np.arange(len(q));tag=np.stack([((addr&t)==t) for t in (3,5,6,9,10)],axis=1).astype(int)
    tag=np.tile(tag,(1,15))
    a=q.astype(int).copy();sg=np.zeros((len(a),76),int)
    for i in reversed(range(75)):
        p,c=edges[i];v=(a[:,i]*(1-2*(sg[:,p]^sg[:,c]))+64*sg[:,p])%128
        sg[:,p]=(v>>6)^((v>>5)&1)^tag[:,i]
        a[:,i]=v^(sg[:,p]<<6)
    assert np.array_equal((a>>6)^((a>>5)&1),tag)
    assert np.max(abs(abs(np.sum(decode(a,edges)[0]*decode(q,edges)[0],axis=1))-1))<2.e-12
    assert np.array_equal(a%2,q%2)
    dead=np.empty_like(a,bool);live=np.zeros((len(q),76),bool);live[:,0]=True
    for j,(p,c) in enumerate(edges):
        dead[:,j]=~live[:,p];live[:,c]=live[:,p]&(a[:,j]%64!=0);live[:,p]&=a[:,j]%64!=32
    bad=0;must=0;pre=[];ranks=[]
    for t in followers:
        block=(a[:,5*t:5*t+5]^a[:,5*t-5:5*t]);G=block[:1216].reshape(76,16,5)
        mixed=G^G[:1]^G[:,:1]^G[:1,:1]
        ranks.append(env['gf2_rank'](((mixed.reshape(-1,5,1)>>np.arange(6))&1).reshape(-1,30)))
        try:
            env['prepare_47_batch'](a,t,[15,7],dead[:,5*t:5*t+5])
        except AssertionError as ex:
            assert np.any(mixed&1)
            pre.append(t)
        for j in range(5):
            ix=t*5+j;low=block[:,j]&1
            if np.any(mixed[:,:,j]&1):bad+=1
            care=(k[:,ix]==0)&(k[:,ix-5]==0)&~dead[:,ix]&~dead[:,ix-5]
            # Each mandatory edge enforces H[h] XOR L[l] == low on a bipartite graph.
            # A contradiction is independent of every proposed filling of omitted cells.
            parent=np.arange(77+16);par=np.zeros(77+16,int)
            def root(i):
                s=0
                while parent[i]!=i:s^=par[i];i=parent[i]
                return i,s
            for i in np.flatnonzero(care):
                x,u=root(i//16);y,v=root(77+i%16)
                if x==y:
                    if u^v!=low[i]:must+=1;break
                else:parent[x]=y;par[x]=u^v^low[i]
    return dict(prep_failed=pre,lsb_nonadditive=bad,lsb_impossible_even_if_filled=must,mixed_rank=ranks)
def bits(x):return int.from_bytes(np.packbits(x.T.ravel(),bitorder='little').tobytes(),'little')
def matrix(z,h,l):
    return np.unpackbits(np.frombuffer(z.to_bytes((h*l+7)//8,'little'),np.uint8),bitorder='little')[:h*l].reshape(l,h).T.copy()
def pivots(basis,mask):
    p={}
    for v in basis:
        a=v&mask
        while a:
            i=(a&-a).bit_length()-1
            if i not in p:p[i]=(a,v);break
            y,z=p[i];a^=y;v^=z
    return p
def interpolate_mask(p,mask,t):
    v=t&mask;y=0;rest=0
    while v:
        i=(v&-v).bit_length()-1
        if i not in p:
            rest|=1<<i;v^=1<<i
        else:
            c,d=p[i];v^=c;y^=d
    return y,rest
def repair(rest,h,l,rng):
    G=matrix(rest,h,l)
    pure=G[:,:1]^G[:1,:]^G[0,0];G^=pure
    prod=[]
    while G.any():
        i,j=divmod(G.argmax(),l);a=G[:,j].copy();b=G[i].copy()
        G^=a[:,None]&b;prod.append((a,b))
    # Mix the factorization before pairing so past products can serve all low slices.
    # For L_i^T R_i + L_j^T R_j, add L_j into L_i and R_i into R_j.
    if len(prod)>1:
        for i,j in rng.integers(len(prod),size=(len(prod)*6,2)):
            if i!=j:
                prod[i][0][:]^=prod[j][0]
                prod[j][1][:]^=prod[i][1]
    if len(prod)%2:prod.append((np.zeros(h,np.uint8),np.zeros(l,np.uint8)))
    cols=[];chk=bits(pure)
    for z in range(0,len(prod),2):
        a,b=prod[z];c,d=prod[z+1]
        mix=(a[:,None]&b)^(c[:,None]&d)
        gate=(a[:,None]^d)&(c[:,None]^b)
        assert np.array_equal(mix,gate^(a&c)[:,None]^(b&d))
        cols.append(bits(mix));chk^=cols[-1]
    assert rest==chk
    return cols
def compile_cost(words,kdc,layout,masked,seed=2026):
    n=len(words);h,l=(77,16) if layout=='47' else (32,32)
    assert (h==77 and n==1219) or (h==32 and n==1024)
    selector=11 if h==77 else 12
    purecost=h-1-(h-1).bit_length()+l-1-(l-1).bit_length()
    width=selector+35+purecost+2
    assert width<=128
    pad=h*l-n
    low=np.tile(np.arange(l),h);high=np.repeat(np.arange(h),l)
    basis0=[(1<<(h*l))-1]+[bits((high==i).reshape(h,l)) for i in range(1,h)]+[bits((low==j).reshape(h,l)) for j in range(1,l)]
    prev=np.zeros((n,5),int);delta=[];endpoint=[];paid=[];defects=[];mixed=[];rng=np.random.default_rng(seed)
    mixrng=np.random.default_rng(seed+1)
    for t in range(15):
        target=words[:,t*5:t*5+5].astype(int)
        k=kdc[:,t*5:t*5+5].astype(int)
        obs=target^prev
        basis=basis0.copy();num=0
        if layout=='55':
            X=make_basis(((obs>>5)&1).astype(np.uint8),[0,1,2],58,rng)
            basis+=[bits(col.reshape(h,l)) for col in X.T];num=58
        plan=[];miss0=0
        for bi in reversed(range(6)):
            for lane in range(5):
                care=(k[:,lane]<=bi) if masked else np.ones(n,bool)
                mask=bits(np.pad(care,(0,pad)).reshape(h,l));y=bits(np.pad((obs[:,lane]>>bi)&1,(0,pad)).reshape(h,l))
                plan.append((int(care.sum()),lane,bi,mask,y))
        # Count incompatible columns against the frozen 58-product span, even allowing perfect optimisation.
        if layout=='55':
            for _,lane,bi,mask,y in plan:
                _,rem=interpolate_mask(pivots(basis,mask),mask,y)
                miss0+=int(rem!=0)
        defects.append(miss0)
        batch=np.zeros_like(prev);charges=[]
        for _,lane,bi,mask,y in sorted(plan,reverse=True):
            z,rem=interpolate_mask(pivots(basis,mask),mask,y)
            add=repair(rem,h,l,mixrng);basis.extend(add);num+=len(add);charges.append(len(add))
            out=z^rem
            assert ((out^y)&mask)==0
            batch[:,lane]|=matrix(out,h,l).ravel()[:n].astype(int)<<bi
        prev=prev^batch;delta.append(batch);endpoint.append(prev.copy())
        assert not np.any((prev^target)>>k)
        if not masked: assert np.array_equal(prev,target)
        paid.append(num);mixed.append(charges)
    for ix0 in reversed(range(15)):
        prev^=delta[ix0]
        assert np.array_equal(prev,endpoint[ix0-1] if ix0 else np.zeros_like(prev))
    final=np.hstack(endpoint)
    assert np.array_equal(final[:76],words[:76])
    changed=int(np.sum(final!=words));bitschanged=int(np.unpackbits((final^words).astype(np.uint8)).sum())
    charges=sum(paid)+15*(purecost+2*(layout=='55'))
    prices=price(9,45,5,charges) if layout=='47' else price(26,16,5,charges)
    return dict(width=width,cache=purecost,paid=paid,contradictions=defects,changed=changed,bit_changes=bitschanged,**prices),final
if __name__=='__main__':
    out={}
    assert __debug__
    for pct in map(int,sys.argv[1:]):
        z=np.load(HERE/f'r2_words76_{pct}.npz');q=z['words'].astype(int);kk=z['k'];edges=z['edges']
        pre=preflight(q,edges,kk)
        canonical_q=canonical(q,edges)
        data=dict(pre=pre)
        print('preflight',pct,pre,flush=True)
        for scheme,num in [('47',1219),('55',1024)]:
            cur=canonical_q[:num];k=kk[:num]
            for masked in (False,True):
                key=scheme+('_holes' if masked else '_fixed')
                res,target=compile_cost(cur,k,scheme,masked)
                data[key]=res
                print(pct,key,res['CCX'],sum(res['contradictions']),res['changed'],res['bit_changes'],peak(),flush=True)
                if masked and num==1219:np.save(HERE/f'r2_completion_{pct}.npy',target.astype(np.uint8),allow_pickle=False)
        out[pct]=data;save('r2_price.json',dict(data=out,peak=peak()))
