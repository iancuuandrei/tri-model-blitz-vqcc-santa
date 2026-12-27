# SPDX-License-Identifier: Apache-2.0
"""Shared inverse for the eight terminal cells in a native degree-17 finish."""
from functools import cache
import kickmix as km
from tower_inverse import apply_inplace_linear,rows_from_columns,phase_product,kernel,init_norm,erase_norm
from field_tensor import invert_binary_columns


@cache
def powers(width):
    import gf24_nested_norm as A
    if width==24:
        columns=[A.mul24(1<<j,1<<j,2048) for j in range(24)]
    else:
        assert width==12
        columns=[A.FIELD.mul(1<<j,1<<j) for j in range(12)]
    return rows_from_columns(columns),invert_binary_columns(columns)


def sq(b,x,back=False):
    apply_inplace_linear(b,x,powers(len(x))[int(back)])


def reverse_pair(b,O,s,a,U,V,rec,counts,outer=False):
    """For U=s*u, V=s*v+a*u, first form s*V+a*U=s²*v in characteristic two.
    The two divisions by s and s² share the same inverse of norm(s).
    HMR masks refer to V, U, s²*v, N*u, N²*v and 1/N respectively.
    """
    A=O.A
    assert b.num_allocated_qubits<=865
    tensor=A.tensor24(2048)
    p=b.alloc_qubits(24)
    A.product(b,s,V,p,2048)
    A.product(b,a,U,p,2048)
    b.swap(V,p)
    prior=b.alloc_bits(24)
    b.hmr(p,prior)
    b.free(p)
    old_u=O._adjoint_consume(b,s,U,2048)
    sq(b,s)
    old_v=O._adjoint_consume(b,s,V,2048)
    sq(b,s,True)
    inv=O._inverse_norm(b,s,2048)
    mu=O._consume_halves(b,inv,U)
    sq(b,inv)
    mv=O._consume_halves(b,inv,V)
    sq(b,inv,True)
    im=b.alloc_bits(12)
    b.hmr(inv,im)
    b.free(inv)
    # Repay all measured values in the basis in which they were erased.
    phase_product(b,s,V,prior,tensor)
    phase_product(b,a,U,prior,tensor)
    b.free(prior)
    phase_product(b,s,U,old_u,tensor)
    b.free(old_u)
    sq(b,s)
    phase_product(b,s,V,old_v,tensor)
    sq(b,s,True)
    b.free(old_v)
    n=init_norm(b,s[:12],s[12:],2048)
    O.Phase12.phase_inverse_twelve_polynomial(b,n,im)
    b.free(im)
    for word,masks in ((U,mu),(V,mv)):
        if word is V:sq(b,n)
        for half,m in zip((word[:12],word[12:]),masks):
            phase_product(b,n,half,m,kernel(12))
            b.free(m)
        if word is V:sq(b,n,True)
    erase_norm(b,s[:12],s[12:],n,2048)
    b.free(n)
    if outer:
        for y,mask in zip((V,U),rec,strict=True):
            phase_product(b,a,y,mask,tensor)
            b.free(mask)
    else:
        A.repay_product_input(b,U,rec[1])
        A.repay_product_input(b,V,rec[0])
    counts['shared_terminal']+=1


def install(f,v,ce,counts):
    def final(b,A,Be,U,W,H,reverse,recs=None):
        size=(len(U)-1)//2
        if not reverse:recs={0:f.pop('_cell0_debt')}
        for i in (reversed(range(size)) if reverse else range(1,size)):
            m=f['places'][i]
            J=f['chart'](len(A),m.d)
            f['transform'](b,A,J)
            f['transform'](b,Be,J)
            a,be=A[:2],Be[:2]
            u=U[2*i:2*i+2]
            w=W[2*i:2*i+2]
            theta=f['hroot'](i)
            if not reverse:f['top_trace'](b,a,w,H,i,size)
            f['add_pair'](b,a,be,theta)
            f['add_pair'](b,w,u,theta)
            f['native_place'](b,[a,be,u,w],m.d)
            flat=f['flat']
            if reverse:
                reverse_pair(b,f['O'],flat(be),flat(a),flat(u),flat(w),recs[i],counts,outer=i==0)
            else:
                recs[i]=f['jet_prefix'](b,flat(be),flat(a),flat(u),flat(w))
            f['native_place'](b,[a,be,u,w],m.d)
            f['add_pair'](b,w,u,theta)
            f['add_pair'](b,a,be,theta)
            if reverse:f['top_trace'](b,a,w,H,i,size)
            f['transform'](b,Be,J,True)
            f['transform'](b,A,J,True)
        return {} if reverse else recs
    f['final_cells']=final
