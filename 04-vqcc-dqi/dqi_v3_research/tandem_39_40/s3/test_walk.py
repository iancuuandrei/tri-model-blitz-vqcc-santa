# SPDX-License-Identifier: Apache-2.0
"""Paired #76 fwalk dispatch. Test doubles for unchanged reciprocal services,
leaf scalar division and the fused-zero final jet inverse. No native build.
Run from tandem_39_40 via python -I -B guard.py s3/test_walk.py.
"""
from primitives76 import (ROOT,BLOCK,A,M,NS,Builder,Place,pack,pick,select,scope,km,
                          wave,T,module,dataclasses,xor_product,zipfile,cache)
from sweep76 import install
from collections import Counter
import os,json,inspect,random
from pathlib import Path

SEED, SHOTS = 397640, 64
K = Place(2048)


def times(x,y):
    lo,hi = K.reduce(M.pmul([x&4095,x>>12],[y&4095,y>>12]))
    return lo | (hi<<12)


def quotient(y,x):
    lo,hi = K.quotient([y&4095,y>>12],[x&4095,x>>12])
    return lo | (hi<<12)


def norm(x):
    return times(x,x^(x>>12))


def charge(b,mask,values):
    b.phase ^= sum(((v&m).bit_count()%2)<<j for j,(m,v) in enumerate(zip(b.lanes(mask), values,strict=True)))


def inv_norm(b,s,d):
    assert d==2048
    word = b.alloc_qubits(12)
    b.put(word,[M.inv(norm(x)) for x in b.lanes(s)])
    return word


def stream(b,s,pairs,constant,scalar,d):
    assert d==2048 and constant is None
    xs = b.lanes(s)
    if scalar is not None:
        charge(b,scalar,[M.inv(norm(x)) for x in xs])
    for w,mask in pairs:
        charge(b,mask,[quotient(y,x) for x,y in zip(xs,b.lanes(w))])


def leaf(b,f,c,e,q,d,ds,reverse,prior):
    # #76 leaf E is still the unmodified B(1).
    one = lambda pair:[x^y for x,y in zip(*map(b.lanes,pair))]
    values = [M.div(u^M.mul(x,y),d) for u,x,y in zip(b.lanes(e),one(c),one(q))]
    for w in ds:
        op = M.mul if reverse else M.div
        b.put(w,[op(x,s) for x,s in zip(b.lanes(w),values)])
    return None


def load():
    O = module('test_direct',km=km,A=A,dataclass=dataclasses.dataclass,
               _inverse_norm=inv_norm, xor_product=xor_product, restore_with_shared_norm=None)
    with zipfile.ZipFile(pack) as z:
        select(pick(z,'direct_carry_arithmetic'),'direct_carry_arithmetic',
               {'DivisionRecord','_adjoint_consume','_consume_halves','divide_deferred'},vars(O))
    O.Prior = NS(inverse_twelve_deferred=lambda b,w:None)
    A._repay_norm_source_masks = lambda *a:None
    module('phase_lift',norm_paid=lambda b,s,p,d:inv_norm(b,s,d),
           emit=lambda b,s,z,p,d:stream(b,s,p,None,None,d))
    module('leaf_schedule',leaf_div=leaf)
    CE=NS(restore_multi=None)
    V=NS(P=NS(DirectArithmetic=O,Arithmetic=A))
    module('stack_core',counts=Counter())
    rs = dict(os=os,stream=stream,km=km,phase_product=T.phase_product)
    select((ROOT/'return_pass.py').read_text(),'return_pass',{'install'},rs)
    assert os.getenv('DQI_BASE')!='1'
    rs['install'](V,CE,None,None)
    f = scope(O,CE)
    f['V']=V
    for name, tag in [('emit_pairwalk.py','restore_divide'),('emit_payload.py','multi_div')]:
        select((BLOCK/name).read_text(), name, {tag}, f)
    return f


def undo_cell_zero(b,f,a,beta,U,W,H,Q):
    # Substitute only the unchanged inverse of fused0. The converter walks
    # already contain the actual forward code and the restoration of h.
    d = f['places'][0].d
    j = f['chart'](len(a),d)
    k = f['chart'](len(beta),d)
    f['transform'](b,a,j)
    f['transform'](b,beta,k)
    theta = f['hroot'](0)
    f['add_pair'](b,W[:2],U[:2],theta)
    roots = [a[:2],beta[:2],U[:2],W[:2]]
    f['native_place'](b,roots,d)
    av,bv,uu,vv = [f['flat'](x) for x in roots]
    native = f['shift_to_native'](d)
    theta_k = (theta[0][0]^M.mul(native,theta[1][0])) | (theta[1][0]<<12)
    al,bl,ul,vl,q = map(b.lanes,(av,bv,uu,vv,Q))
    s = [y ^ times(x,t^theta_k) for x,y,t in zip(al,bl,q)]
    u = [quotient(x,t) for x,t in zip(ul,s)]
    v = [quotient(y^times(x,c),t) for x,c,y,t in zip(al,u,vl,s)]
    b.put(uu,u)
    b.put(vv,v)
    ctx = inspect.getclosurevars(f['final_cells']).nonlocals['ctx']
    for w,m in zip((vv,uu),ctx['fused0_masks']):
        T.phase_product(b,av,w,m,A.tensor24(2048))
        b.free(m)
    ctx['fused0_masks']=None
    f['native_place'](b,roots,d)
    f['add_pair'](b,W[:2],U[:2],theta)
    f['top_trace'](b,a[:2],W[:2],H,0,8)
    f['transform'](b,beta,k,True)
    f['transform'](b,a,j,True)


def run(f):
    b = Builder(SHOTS,SEED)
    rng = random.Random(SEED+1)
    b.state[:865] = [rng.getrandbits(SHOTS) for _ in range(865)]
    # First two lanes have one identically zero payload. Last is both zero.
    for j in range(35*12,69*12):
        b.state[j] &= ~((1<<(SHOTS-1))|(1<<int(j>=52*12)))
    initial = b.state[:865]
    words = [list(range(12*i,12*(i+1))) for i in range(71)]
    a,beta,U,W = words[:18],words[18:35],words[35:52],words[52:69]
    H,Q = words[69:71]
    f['_border'](b,a,H,Q,U,beta)  # Only the fused-zero context capture.
    data = f['fwalk'](b,a,beta,[U,W],17,False,None)
    fw = b.ccx_count
    boundary = (b.state[:865],b.phase,list(b.masks))
    assert b.state[:420]==initial[:420] and b.state[852:865]==initial[852:865]
    negative = b.phase.bit_count()
    assert negative>0
    undo_cell_zero(b,f,a,beta,U,W,H,Q)
    base = b.ccx_count
    f['fwalk'](b,a,beta,[U,W],17,True,data)
    b.check()
    assert b.phase == 0 and b.state[:865]==initial
    return (boundary,b.masks,b.state[:865],b.phase),dict(
        fw_subset=fw,rv_subset=b.ccx_count-base,hmr_bits=len(b.masks),
        negative_midpoint_signs=negative, scratch_peak=b.peak-865, restored=True,
        sign_errors=b.phase.bit_count(),cx=b.cx_count,swaps=b.swaps)


def main(grouped=False):
    f=load()
    first, base = run(f)
    census={}
    def audit(rv,counts):
        census['reverse' if rv else 'forward']=[dict(group=a,delta=d,m=m,sites=n)
                                                 for (a,d,m),n in sorted(counts.items()) if n]
    install(f,wave,audit=audit,grouped=grouped)
    last, candidate=run(f)
    assert first==last
    savings={k:base[k]-candidate[k] for k in ('fw_subset','rv_subset')}
    assert list(savings.values())==[225,752 if grouped else 345]
    out=dict(VERIFIED_isolated=dict(seed=SEED,shots=SHOTS,raw_Fwalk_model=savings,
             baseline=base,candidate=candidate,bindings=census,matched_boundaries=True,
             identical_masks=True,scope='Real #76 walk. Value and phase oracles for unchanged reciprocal services, leaf and inverse jet zero. Subset totals exclude oracle costs.'),
             PROJECTED=dict(saved=sum(savings.values()),Q=889))
    Path('walk_joint.json' if grouped else 'walk.json').write_text(json.dumps(out,indent=2)+'\n')
    print(savings,base,candidate)


if __name__=='__main__':
    main()
