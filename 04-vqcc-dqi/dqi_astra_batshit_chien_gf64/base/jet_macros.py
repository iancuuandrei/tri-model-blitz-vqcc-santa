# SPDX-License-Identifier: Apache-2.0
"""Joint coefficient and jet update by three field products, with one live scratch word."""
from pathlib import Path
import sys,json,inspect
from functools import lru_cache
import test_arithmetic as ta
import kickmix as km
from tower_inverse import xor_product,apply_inplace_linear,rows_from_columns
import field_tensor as ft
from quantum_reciprocal import xor_linear
from instrumentation import toom12
P=Path(__file__).resolve().parent
runs=(P/'stack/fixed_input/runs') if (P/'stack/fixed_input/runs').exists() else (P/'fusion/fixed_input/runs')
jet=runs/'20261119T035200Z-dqi-split-finish'
block=runs/'20261118T033800Z-dqi-block-source'
sys.path[:0]=[str(jet),str(block),str(runs/'20261118T032100Z-dqi-outer-splice'),str(runs/'20261117T214100Z-dqi-direct-bezout'),str(runs/'20261117T184500Z-dqi-source-gauss')]
import terminal_jet_native as old
from compact_finish import kmul,basis
from quadratic import M,places,pad
from source_maps import inverse,mv,transpose
from types import SimpleNamespace
import tower_inverse as tower
terms=toom12()
orig=ft.multiplication_tensor()
def mul(b,left,right,target):
    active=tower.kernel(len(target))
    ft.accumulate_product(b,left,right,target,terms if active is orig else active)
xor_product=mul
O=SimpleNamespace(A=ta.A)
for f,start,stop in [('emit_source.py','@lru_cache(None)\ndef cols','\ndef source_walk'),('emit_finish_member.py','@lru_cache(None)\ndef hroot','\ndef final_cells')]:
    raw=(block/f).read_text()
    exec(compile(raw[raw.index(start):raw.index(stop)],str(block/f),'exec'),globals())

def joint(b,s,a,u,w,H,i):
    # The low and high products occupy the same live temporary in succession.
    # Preserve the measured word order of the original terminal.
    t=b.alloc_qubits(24)
    ta.A.product(b,a,w,t,2048)
    d=places[i].d
    c0,c1=trace_row(i,8)[0]
    axpy(b,t[:12],H,c0)
    axpy(b,t[12:],H,c1^M.mul(c0,shift_to_native(d)))
    b.cx(s,a);b.cx(u,w)
    ta.A.product(b,a,w,t,2048)
    b.cx(u,w);b.cx(s,a)
    b.swap(w,t)
    m=b.alloc_bits(24)
    b.hmr(t,m);b.free(t)
    tv=ta.A.make_record(b,m)
    tu=ta.A.emit_prefix(b,s,u,2048)
    b.cx(u,w)
    return tv,tu

def hermite(i,fast):
    b=km.CircuitBuilder()
    a,s,u,w=[[b.create_quantum_register(12,f'{k}{j}') for j in range(2)] for k in ('a','s','u','w')]
    H=b.create_quantum_register(12,'H')
    if not fast:top_trace(b,a,w,H,i,8)
    theta=hroot(i)
    add_pair(b,a,s,theta);add_pair(b,w,u,theta)
    native_place(b,[a,s,u,w],places[i].d)
    arg=(b,flat(s),flat(a),flat(u),flat(w))
    tv,tu=joint(*arg,H,i) if fast else old.prefix(globals(),*arg)
    return b, [*tv.old_target_mask,*tu.old_target_mask]

def border(fast):
    b=km.CircuitBuilder()
    p0,p1,d0,d1,hi=[b.create_quantum_register(12,s) for s in ('p0','p1','d0','d1','hi')]
    t=b.alloc_qubits(12)
    if fast:
        b.cx(hi,t);mul(b,p1,d1,hi);b.cx(hi,t)
        b.cx(p0,p1);b.cx(d0,d1)
        mul(b,p1,d1,t)
        b.cx(d0,d1);b.cx(p0,p1)
    else:
        mul(b,p1,d1,hi)
        mul(b,p0,d1,t)
        mul(b,p1,d0,t)
    b.swap(p1,t)
    m=b.alloc_bits(12);b.hmr(t,m);b.free(t)
    t=b.alloc_qubits(12)
    mul(b,p0,d0,t)
    if fast:b.cx(t,p1)
    b.swap(p0,t)
    n=b.alloc_bits(12);b.hmr(t,n);b.free(t)
    return b,[*m,*n]

def main():
    out=P/'jet'
    out.mkdir(exist_ok=True)
    records={}
    for i in range(-1,8):
        item={}
        for fast in [False,True]:
            b,m=border(fast) if i<0 else hermite(i,fast)
            c=b.finish_circuit()
            name=('before' if not fast else 'after')+str(i)
            c.to_file(str(out/(name+'.kmb')),format='kmb')
            item[name]=dict(Q=c.num_qubits,T=c.operation_statistics().num_toffoli_like,ops=len(c),mask=[x.id for x in m])
        a,z=item.values()
        assert a['Q']==z['Q'] and a['mask']==z['mask']
        assert (a['T'],z['T'])==((168,126) if i<0 else (336,297))
        records[i]=item
        print(i,a['T'],z['T'],a['ops'],z['ops'],flush=True)
    (out/'interfaces.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()

