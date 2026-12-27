# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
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


def reverse_pair(b,O,s,a,U,V,rec,counts):
    from r2_early import sequential
    A=O.A
    sequential(b,O,s,a,U,V)
    A.repay_product_input(b,U,rec[1])
    A.repay_product_input(b,V,rec[0])
    counts['shared_terminal']+=1


def install(f,v,ce,counts):
    """The forward circuit uses m4's Hermite jet. Only the return changes."""
    original=f['final_cells']
    def final(b,A,Be,U,W,H,reverse,recs=None):
        assert reverse
        size=(len(U)-1)//2
        for i in reversed(range(size)):
            m=f['places'][i]
            J=f['chart'](len(A),m.d)
            f['transform'](b,A,J)
            f['transform'](b,Be,J)
            a,be=A[:2],Be[:2]
            u=U[2*i:2*i+2]
            w=W[2*i:2*i+2]
            theta=f['hroot'](i)
            f['add_pair'](b,a,be,theta)
            f['add_pair'](b,w,u,theta)
            f['native_place'](b,[a,be,u,w],m.d)
            flat=f['flat']
            reverse_pair(b,f['O'],flat(be),flat(a),flat(u),flat(w),recs[i],counts)
            f['native_place'](b,[a,be,u,w],m.d)
            f['add_pair'](b,w,u,theta)
            f['add_pair'](b,a,be,theta)
            f['top_trace'](b,a,w,H,i,size)
            f['transform'](b,Be,J,True)
            f['transform'](b,A,J,True)
        return {}
    f['final_cells']=final
