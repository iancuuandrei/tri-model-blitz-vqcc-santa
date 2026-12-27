# SPDX-License-Identifier: Apache-2.0
"""A stream of public parity checks on Tr(D(x)^3), using 14 overlapping intervals."""
from trace_plan import bits, chart, plan
import json
from functools import wraps

def cell(b,d,v,m,lad,acc,out,closing):
    from tower_inverse import apply_inplace_linear,rows_from_columns
    from field_tensor import invert_binary_columns
    from narrow_field130 import _selected_parity_ccz
    rows,lin=chart()
    inv=tuple(invert_binary_columns(rows_from_columns(rows)))
    apply_inplace_linear(b,d,rows)
    first=[lad[i] for i in range(5)]
    if closing>=0:first[-1]=acc[closing]
    for j in bits(out | (1<<closing if closing>=0 else 0)):
        for k in bits(lin): b.cx(d[k],acc[j])
    b.x(d)
    for k in range(5-(closing>=0)):b.init_and(d[2*k],d[2*k+1],first[k])
    if closing>=0:
        for q in first[:4]:b.cx(q,first[-1])
    for j in bits(out):
        for q in first:b.cx(q,acc[j])
    active=b.alloc_bits(1)
    b.bit_store(active,False)
    b.bit_store(active[0],True,control=m)
    b.push_condition(active[0])
    # Seven controls, five intermediate products, one final CCZ with the payload.
    factors=[*first,d[10],d[11]]
    operands=[(factors[0],factors[1])]+[(lad[4+i],factors[i+1]) for i in range(1,5)]
    for i,(l,r) in enumerate(operands):b.init_and(l,r,lad[5+i])
    _selected_parity_ccz(b,lad[9],d[11],[v],m)
    for i in reversed(range(5)):b.del_and(*operands[i],lad[5+i])
    b.pop_condition()
    b.bit_store(active,False);b.free(active)
    for k in reversed(range(5)):b.del_and(d[2*k],d[2*k+1],first[k])
    b.x(d)
    apply_inplace_linear(b,d,inv)

def install(v,folder):
    adaptive=v.Adaptive
    old=adaptive.emit_scan
    scan=adaptive.OriginalScan
    normal=scan.point_cell
    emits,closes,checks=plan()
    assert tuple(sorted(adaptive.geometry()['fixed_points']))==tuple(range(1,70))
    assert tuple(scan.fft_geometry()['cosets'])==tuple(range(0,4096,32))
    assert scan.F.modulus==0x1053
    @wraps(old)
    def run(b,D,K,masks,record,**kw):
        assert kw.get('positions',4095)==4095 and kw.get('start_index',0)==0
        pos=70
        count=0
        acc=b.alloc_qubits(14)
        def each(builder,d,value,mask,ladder):
            nonlocal pos,count
            assert b is builder and tuple(d)==tuple(D[pos%32]) and tuple(value)==tuple(K[pos%32])
            if emits[pos] or closes[pos]>=0:
                cell(b,d,value,mask,ladder,acc,emits[pos],closes[pos])
                count+=1
            else:
                normal(b,d,value,mask,ladder)
            pos+=1
        scan.point_cell=each
        try:report=old(b,D,K,masks,record,**kw)
        finally:scan.point_cell=normal
        assert pos==4096
        b.free(acc)
        report.update(static_T=11*4026-len(checks),quantum_helpers=24,checks=len(checks),
                      touched=count,actual_T_law='5 products per touched cell less one per check; 6 additional gates when selected; untouched cells cost 11 if selected')
        (folder/'trace_scan.json').write_text(json.dumps(report,indent=2))
        print('trace scan',count,len(checks),flush=True)
        return report
    adaptive.emit_scan=run
