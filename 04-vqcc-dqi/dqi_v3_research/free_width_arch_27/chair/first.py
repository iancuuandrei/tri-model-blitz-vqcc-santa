# SPDX-License-Identifier: Apache-2.0
"""Literal first Y transition from 70 raw moment words on the R26 orientation.
No roots, amplitude or precalculated coefficient is supplied to the gate circuit.
"""
from product import *
import ast
from functools import cache
from chart import sqrt_words
from pivot import payprod
from first_column import make,scale,clear
from head import pt
g=B.g
def parity_map(cols,mask):
    return sum(((int(x)&int(mask)).bit_count()&1)<<i for i,x in enumerate(cols))
def add_map(cols,k):
    t=0
    for bit in g.bits(k):t^=int(cols[bit])
    return t
def base_mul(a,b):return int(B.r16.M.mul(int(a),int(b)))
@cache
def net(full):
    columns=[base_mul(1<<j,1<<j)<<(12*k) for k in range(2) for j in range(12)]
    if not full:
        transformed=[g.mul24(1<<i,1<<i) for i in range(24)]
        array=[(a,parity_map(transformed,b),z) for a,b,z in B.tensor24()]
    else:
        archive=LAB/'source76'/'polarized_gf16_kernels.py'
        assert checksum(archive)=='e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2'
        (leaf,)=[ast.literal_eval(d.value) for d in ast.parse(archive.read_text(encoding='utf-8-sig')).body
            if isinstance(d,ast.Assign) and getattr(d.targets[0],'id',None)=='OUTER2X2_GF4_11']
        def four(u):
            # ((d0*a^2,d0*b^2),(d1*a^2,d1*b^2)) -> low q digit and carry.
            ac,ad,bc,bd=[(u>>(12*i))&4095 for i in range(4)]
            return (ac^base_mul(2048,ad^bd))|((bc^base_mul(2048,bd)^ad^bd)<<12)|((ad^bd)<<24)|(bd<<36)
        _,ev,weights=g.tensor_gf4096_42()
        array=[]
        for i,(x,y) in enumerate(ev):
            src=[x,y,x<<12,y<<12]
            wa,wb=weights[2*i:2*i+2]
            dst=[four(q<<(12*k)) for k in range(4) for q in (wa,wb)]
            for a,b,w in leaf:array.append((add_map(src,a),parity_map(columns,add_map(src,b)),add_map(dst,w)))
    assert len(array)==(154 if full else 99) and all(a and b and z for a,b,z in array)
    for i in range(24):
        for j0 in range(24):
            u,v=1<<i,1<<j0;ans=0
            for a,b,c in array:
                if a&u and b&v:ans^=c
            y=g.mul24(u,g.mul24(v,v))
            if full:
                high=base_mul(v>>12,v>>12)
                y|=base_mul(high,(u&4095)^(u>>12))<<24
                y|=base_mul(high,u>>12)<<36
            assert ans==y,(full,i,j0,ans,y)
    return array
def border(s,c,r,b):
    # The low correction is b^2 * conjugate(d). Change H[1] only after
    # consuming H[1] in the forward pass, and restore it first on return.
    sqrt_words(s,[b],True)
    B.add(s,c[1],c[0])
    for i in range(2):B.xorprod(s,b,c[i],r[i])
    B.add(s,c[1],c[0]);sqrt_words(s,[b])

def first(s,w,undo=None):
    c=w[:2]
    n=pt.norm(s,c);p=make(s,n,False)
    if undo is None:
        pt.norm(s,c,n)
        for i,x in enumerate(c):
            y=s.alloc(12);B.xorprod(s,p,x,y);s.swap(x,y)
            if not i:debt=list(s.hmr(y))
            else:b=y
        B.add(s,c[1],c[0]);pt.norm(s,c,p)
    else:
        b=s.alloc(12);B.xorprod(s,p,c[1],b)
        border(s,c,w[2:4],b)
        old=s.hmr(b);payprod(s,p,c[1],old);s.settle(old)
    for i in (range(17,0,-1) if undo is None else range(1,18)):
        s.emit_bipartite(B.both(c),B.both(w[2*i:2*i+2]),sum(w[4*i:4*i+4],[]),net(i<17))
    if undo is None:
        border(s,c,w[2:4],b)
        debt.extend(s.hmr(b))
        return debt
    for x in c:scale(s,n,p,x,True)
    B.add(s,c[1],c[0]);clear(s,p,n,False);pt.norm(s,c,p)
    pt.pay(s,undo,B.both(c))

def oracle(raw,lin):
    n=len(raw);out=np.empty_like(raw);counter=Counter()
    for pos in range(0,n,4096):
        a=raw[pos:pos+4096,::-1].T.astype(Z);size=a.shape[-1]
        h=B.linear_mat(lin,a).reshape(35,2,size)
        d=qinv(h[0],True);counter.update(map(int,order(h)))
        # Compute q Y1=H+dH^2 by an independent schoolbook product.
        z=h^prod(d[None],prod(h,h,35),35)
        assert not z[0].any()
        z[0]=d;out[pos:pos+size]=z.reshape(70,size).T
    return out,dict(sorted(counter.items()))
def main():
    q='--fast' in sys.argv
    raw=np.vstack([u for _,u in cohorts(q)]).astype(np.uint16)
    n=len(raw);_,lin,_=B.h_matrices();expected,hist=oracle(raw,lin)
    print('VERIFIED order',n,hist,flush=True)
    s=g.ExactGateSim(B.pack(raw.T),n,40,840);before=s.v.copy()
    w=[list(range(i*12,i*12+12)) for i in range(69,-1,-1)]
    B.apply_linear_matrix(s,lin,w)
    assert not s.t_count()
    debt=first(s,w)
    B.equal_sim(s,w,expected.T)
    assert s.live==840 and all(not s.v[z] for z in s.spare)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=B.ag.phase_probe(s,840);after=s.ops.copy()
    first(s,w,debt)
    B.apply_linear_matrix(s,lin,w,True)
    rec=B.ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert a==192+84+16*154+99 and rec['return_T']==228+126+16*154+99
    assert pending==24 and rec['peak_Q']<=880
    rec.update(raw_sha=hashlib.sha256(raw.astype('<u2').tobytes()).hexdigest(),
           output_sha=hashlib.sha256(expected.astype('<u2').tobytes()).hexdigest(),pending=pending)
    if not q:
        assert n==103737 and rec['raw_sha']==json.loads((ROOT27/'receipts'/'product.json').read_text('utf-8-sig'))['VERIFIED']['raw_sha']
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],flush=True)
    finish('first',dict(physical=rec,orders=hist,simple=hist[0],stop=hist.get(35,0),
         pending_jump=sum(v for i,v in hist.items() if 0<i<35),basis_tests=2*24*24,full_tensor=154,last_tensor=99),
         scope='One genuine simple digit or one idle shift at zero. Higher valuation still needs a jump. No full input claim.')
if __name__=='__main__':main()
