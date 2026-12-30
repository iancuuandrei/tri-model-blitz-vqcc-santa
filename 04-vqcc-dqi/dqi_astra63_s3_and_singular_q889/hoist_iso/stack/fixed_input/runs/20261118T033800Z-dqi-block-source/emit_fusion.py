# SPDX-License-Identifier: Apache-2.0
"""All 32 packed scan residues and both leading words, including a full source and phase return."""
from pathlib import Path
chain=Path(__file__).resolve().with_name('emit_chain.py')
exec(compile(chain.read_text().split('\nMIDDLE=centre')[0],str(chain),'exec'))
from compact_finish import factors,kmul,packed,point_l
from quadratic import pad


def qi_component(b,q,p,out,phase=False):
    f=(lambda a,v:phase_product(b,a,v,out,kernel(12))) if phase else (lambda a,v:xor_product(b,a,v,out))
    f(q[0],p[1]);b.cx(p[1],p[0]);f(q[1],p[0]);b.cx(p[1],p[0])


def centre_fused(b,B,Y,frames,reverse,prior):
    ds=[y[0] for y in Y]
    if reverse:
        sig=[b.alloc_qubits(12) for _ in ds]
        for r,q,h,d in frames:
            for p,s in zip(h,sig):qi_component(b,q,p,s)
        for r,q,h,d in frames:
            for p,s,t in zip(h,sig,ds):xor_product(b,r[1],s,t);qi_component(b,q,p,s);b.cx(t,p[0])
        for s in sig:b.free(s)
        scalar_div(b,B[0],ds,True,prior);return None
    debt=scalar_div(b,B[0],ds);sig=[b.alloc_qubits(12) for _ in ds]
    for r,q,h,d in reversed(frames):
        for p,s,t in zip(h,sig,ds):b.cx(t,p[0]);qi_component(b,q,p,s);xor_product(b,r[1],s,t)
    masks=[b.alloc_bits(12) for _ in ds]
    for s,m in zip(sig,masks):b.hmr(s,m);b.free(s)
    for r,q,h,d in frames:
        for p,m in zip(h,masks):qi_component(b,q,p,m,True)
    for m in masks:b.free(m)
    return debt


def with_normalized_head(b,c,q,p,tail,delta,back):
    w=b.alloc_qubits(24);h=[w[:12],w[12:]]
    native_place(b,[q,p],delta);O.A.product(b,flat(q),flat(p),w,2048);native_place(b,[q,p,h],delta)
    xform(b,tail,h,c,delta,back)
    native_place(b,[q,p,h],delta);m=b.alloc_bits(24);b.hmr(w,m);b.free(w)
    phase_product(b,flat(q),flat(p),m,O.A.tensor24(2048));b.free(m);native_place(b,[q,p],delta)


@lru_cache(None)
def interpolator(i,size,j):
    rows=point_l(i,size,j);shift=shift_to_native(places[j].d)
    return tuple((rows[0][k],rows[1][k]^M.mul(shift,rows[0][k])) for k in range(2))


@lru_cache(None)
def tail_scalar(i,size):
    m=places[i];s=m.reduce(factors(i+1,size))
    return tuple(transpose([kmul(m,s,[1,0]),kmul(m,s,[0,1])]))


def update_residues(b,c,Y,i,size,back):
    m=places[i];cc=chart(len(c),m.d)
    if not back:
        for row in Y:transform(b,row[:2],tail_scalar(i,size))
    transform(b,c,cc,True)
    for j in range(i+1,size):
        delta=places[j].d;Cj=chart(len(c),delta);transform(b,c,Cj)
        views=[row[2*(j-i):2*(j-i)+2] for row in Y];native_place(b,[c[:2],*views],delta)
        for row,x in zip(Y,views):
            target=row[:2];Mji=interpolator(i,size,j);transform(b,target,Mji,True)
            O.A.product(b,flat(c[:2]),flat(x),flat(target),2048);transform(b,target,Mji)
        native_place(b,[c[:2],*views],delta);transform(b,c,Cj,True)
    transform(b,c,cc)
    if back:
        for row in Y:transform(b,row[:2],tail_scalar(i,size),True)


def fwalk(b,A,B,Y,n0,reverse,prior,frames=()):
    n=len(A)-1
    if n==1:return {'leaf':centre_fused(b,B,Y,frames,reverse,prior['leaf'] if reverse else None)}
    i=(n0-n)//2;size=(n0-1)//2;d=places[i].d;ca=chart(n+1,d);cb=chart(n,d);cc=chart(n-1,d)
    transform(b,A,ca);transform(b,B,cb)
    if not reverse:
        for row in Y:transform(b,row,cb)
    r,c=A[:2],A[2:];q,e=B[:2],B[2:];h=[row[:2] for row in Y];low=[row[2:] for row in Y];rw=flat(r);qw=flat(q);hw=[flat(p) for p in h]
    if reverse:
        native_place(b,[q,r],d);R=O.divide_deferred(b,qw,rw);native_place(b,[q,r],d)
    else:
        native_place(b,[q,r,*h],d);R,*pdebt=multi_div(b,qw,[rw,*hw]);native_place(b,[q,r,*h],d)
    xform(b,c,r,B,d,False);transform(b,c,ev(n-1),True);transform(b,c,cc);cw=flat(c[:2])
    if reverse:
        native_place(b,[c[:2],q,*h],d);Q,=restore_divide(b,cw,list(zip(hw,prior['up'])),[qw]);native_place(b,[c[:2],q,*h],d)
        update_residues(b,c,Y,i,size,True)
    else:
        native_place(b,[c[:2],q],d);Q=O.divide_deferred(b,cw,qw);native_place(b,[c[:2],q],d)
        for tail,p in zip(low,h):with_normalized_head(b,c,q,p,tail,d,False);transform(b,tail,ev(n-2),True)
    xform(b,e,q,c,d,False);transform(b,e,ev(n-2),True);transform(b,c,cc,True)
    child=fwalk(b,c,e,low,n0,reverse,prior['child'] if reverse else None,(*frames,(r,q,h,d)))
    transform(b,c,cc);transform(b,e,ev(n-2));xform(b,e,q,c,d,True)
    if reverse:
        for tail,p in zip(low,h):transform(b,tail,ev(n-2));with_normalized_head(b,c,q,p,tail,d,True)
        native_place(b,[c[:2],q],d);O.restore_with_shared_norm(b,cw,qw,Q);native_place(b,[c[:2],q],d)
    else:
        update_residues(b,c,Y,i,size,False)
        native_place(b,[c[:2],q,*h],d);up=restore_divide(b,cw,[(qw,Q)],hw);native_place(b,[c[:2],q,*h],d)
    transform(b,c,cc,True);transform(b,c,ev(n-1));xform(b,c,r,B,d,True)
    if reverse:
        native_place(b,[q,r,*h],d);CE.restore_multi(O,b,qw,[(rw,R),*list(zip(hw,prior['pdebt']))],[],[]);native_place(b,[q,r,*h],d)
        for row in Y:transform(b,row,cb,True)
    else:
        native_place(b,[q,r],d);O.restore_with_shared_norm(b,qw,rw,R);native_place(b,[q,r],d)
    transform(b,B,cb,True);transform(b,A,ca,True)
    return {} if reverse else dict(child=child,pdebt=pdebt,up=up)


def fused_truth(a,b,y,n0,n):
    frames=[]
    for i in range((n0-1)//2):
        m=places[i];row,why=deflate(a,b,m)
        if why:raise ZeroDivisionError(why)
        r,q,c,e=row;h=[m.quotient(m.reduce(t),m.reduce(c)) for t in y]
        y=[pad(divexact(add(t,mul(c,z)),m.poly),n-2) for t,z in zip(y,h)]
        frames.append((a,b,r,q,c,e,m,h));a,b=c,e;n-=2
    if not b or not b[0]:raise ZeroDivisionError('terminal')
    vals,ts=packed(frames,[M.div(t[0],b[0]) for t in y],0,0,return_slots=True)
    return [[x for z in vals for x in z[k]]+[ts[k]] for k in range(2)]


walk=fwalk;truth=fused_truth
main_code=main_code.replace("'pairwalk.json'","'packed_native.json'").replace('Full physical source A/B and two dirty payloads, both true W triangular orientations and all source reconstruction, native forward and reverse. Central matrix replaced by identity for this cost separating experiment. Border and gap body excluded.','Native complete two-payload packed scan-numerator coordinates and two leading words, including all source coefficient reconstruction, inverse debts and dirty phase. Final 32-to-35-word scan interpolation and border not included.')
exec(compile('\nstart=time.monotonic();n=args.degree;'+main_code,str(pair_path),'exec'))
