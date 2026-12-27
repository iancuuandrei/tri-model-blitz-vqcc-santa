# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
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
    """Retarget the additive FFT and the mask interpolation to one public field basis.

    The degree-i coefficient index retains its binary decomposition. Only field
    points (including the butterfly right offsets) use the affine enumeration.
    """
    import inspect, mask_gauge135
    from trace_plan import BASIS, FULL, SCAN
    adaptive=v.Adaptive
    scan=adaptive.OriginalScan
    fft=scan.Base
    assert scan.F.modulus==0x1053 and len(set(FULL))==4096
    assert SCAN==FULL[70:]
    def rebind(fn,changes,extra):
        code=inspect.getsource(fn)
        for old,new,count in changes:
            assert code.count(old)==count,(fn.__name__,old,code.count(old))
            code=code.replace(old,new)
        ns={**inspect.unwrap(fn).__globals__,**extra}
        exec(compile(code,'<tower '+fn.__name__+'>','exec'),ns)
        return ns[fn.__name__]
    fg=rebind(fft.fft_geometry,[
        ('evaluate(subspace, 1 << k)','evaluate(subspace, BASIS[k])',1),
        ('evaluate(phi, 1 << k)','evaluate(phi, BASIS[k])',1),
        ('tuple(range(0, 4096, 32))','FULL[::32]',1)
    ],dict(BASIS=BASIS,FULL=FULL))
    fft.fft_geometry=scan.fft_geometry=fg
    fft.emit_fft32=rebind(fft.emit_fft32,[
        ('coset in range(0, 4096, 32)','coset in FULL[::32]',1),
        ('offset ^ size','offset ^ BASIS[k]',2)
    ],dict(BASIS=BASIS,FULL=FULL))
    scan.emit_coset_view=rebind(fft.emit_coset_view,[
        ('coset in range(0, 4096, 32)','coset in FULL[::32]',1)
    ],dict(FULL=FULL))
    scan.syndrome_gauge_plan=lambda:mask_gauge135.make_plan(12,FULL[1:71])
    adaptive.geometry=rebind(adaptive.geometry,[
        ('tuple(range(1, 71))','FULL[1:71]',1),
        ('range(1, 70)','FULL[1:70]',2),
        ('plan.points.index(70)','plan.points.index(FULL[70])',1)
    ],dict(FULL=FULL))
    from dynamic55 import Shortener
    import os
    dynamic=os.environ.get('SCAN55','Clean')=='Full'
    old=adaptive.emit_scan
    normal=scan.point_cell
    emits,closes,checks=plan()
    assert len(checks)==255 and len(SCAN)==4026
    assert all(c<0 or (e>>c)&1==0 for c,e in zip(closes,emits))
    @wraps(old)
    def run(b,D,K,masks,record,**kw):
        assert kw.get('positions',4095)==4095 and kw.get('start_index',0)==0
        pos=0
        count=0
        acc=b.alloc_qubits(14)
        if dynamic:
            # The later scaling is by a nonzero constant and preserves zero.
            log=scan.fft_geometry()['log']
            pivot=adaptive.geometry()['pivot_index']
            all_masks=[record.pivot if log[x]==pivot else masks[log[x]] for x in SCAN]
            controller=Shortener(b,all_masks,acc)
        def each(builder,d,value,mask,ladder):
            nonlocal pos,count
            offset=(pos+70)%32
            assert b is builder and tuple(d)==tuple(D[offset]) and tuple(value)==tuple(K[offset])
            if dynamic:
                assert tuple(mask)==tuple(all_masks[pos])
                controller.cell(pos,d,value,mask,ladder)
                count+=1
            elif emits[pos] or closes[pos]>=0:
                cell(b,d,value,mask,ladder,acc,emits[pos],closes[pos])
                count+=1
            else:
                normal(b,d,value,mask,ladder)
            pos+=1
        scan.point_cell=each
        try:report=old(b,D,K,masks,record,**kw)
        finally:scan.point_cell=normal
        assert pos==4026
        if dynamic:controller.finish()
        b.free(acc)
        report.update(static_T=11*4026-len(checks),quantum_helpers=24,checks=len(checks),
                      touched=count,basis=BASIS,fixed=FULL[1:70],pivot=FULL[70],
                      actual_T_law='5 products per touched cell less one per check; 6 additional gates when selected; untouched cells cost 11 if selected')
        if dynamic:
            report.update(static_T=11*len(SCAN),mode='exact shortening',
                          actual_T_law='11*(4026-|Z|)-255+rank(H[:,Z])',
                          controller_bits=sum(map(len,controller.owned)))
        (folder/'trace_scan.json').write_text(json.dumps(report,indent=2))
        print('trace scan',count,len(checks),flush=True)
        return report
    adaptive.emit_scan=run
