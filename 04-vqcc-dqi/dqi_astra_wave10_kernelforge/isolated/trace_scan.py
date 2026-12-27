# SPDX-License-Identifier: Apache-2.0
"""A two-sided pivot change shortens parity checks around zero classical masks.

All decisions use the classical masks supplied to the decoder. No measured
quantum bits enter the selector. The field checks are valid for every D.
"""
from functools import wraps,cache
from collections import defaultdict
from trace_plan import bits,chart,plan
import json

@cache
def holes():
    outgoing,close,checks=plan()
    # Among rows containing x, P begins last and F ends first. Hence every
    # row affected by deletion of x is live throughout [P.start,F.end].
    active={}
    regions={}
    opens=defaultdict(list)
    ends=defaultdict(list)
    for l,r,k,w in checks:
        opens[l].append((r,k))
    for x in range(70,4096):
        for r,k in opens[x]:
            assert k not in active
            active[k]=(x,r)
        mask=outgoing[x] | (0 if close[x]<0 else 1<<close[x])
        if mask:
            lanes=list(bits(mask))
            P=max(lanes,key=lambda j:active[j][0])
            F=min(lanes,key=lambda j:active[j][1])
            l,r=active[P][0],active[F][1]
            assert l<=x<=r
            regions[x]=(l,r,P,F,mask)
            ends[r].append(x)
        if close[x]>=0:assert active.pop(close[x])[1]==x
    assert not active
    starts=defaultdict(list)
    for x,(l,r,P,F,m) in regions.items():starts[l].append(x)
    for a in starts.values():a.sort(key=lambda i:regions[i][1])
    return regions,starts,ends

@cache
def views():
    from tower_inverse import rows_from_columns
    from field_tensor import invert_binary_columns
    rows,lin=chart()
    inv=tuple(invert_binary_columns(rows_from_columns(rows)))
    return rows,lin,inv

def apply_chart(b,d,v,m,lad,acc,out,closing,state):
    from tower_inverse import apply_inplace_linear
    from narrow_field130 import _selected_parity_ccz
    pivot,members,spare=state
    active,change,ordinary=spare
    rows,lin,inv=views()
    apply_inplace_linear(b,d,rows)
    b.x(d)
    first=list(lad[:5])
    for k in range(4):b.init_and(d[2*k],d[2*k+1],first[k])
    if closing<0:
        b.init_and(d[8],d[9],first[4])
    else:
        first[4]=acc[closing]
        # If this lane was dropped it is already clean. Otherwise the
        # accumulated bit is q(D(x)), including the affine correction.
        b.bit_store(ordinary,True)
        b.cx(pivot[closing],ordinary)
        b.push_condition(pivot[closing])
        b.init_and(d[8],d[9],first[4])
        b.pop_condition()
        b.push_condition(ordinary)
        for q in first[:4]:b.cx(q,first[4])
        for k in bits(lin):b.cx(d[k],first[4])
        if lin.bit_count()&1:b.x(first[4])
        b.pop_condition()
    # Use one product wire temporarily for the trace, before building the
    # root phase. Correct for the complemented chart in both directions.
    def toggle():
        for q in first[:4]:b.cx(q,first[4])
        for k in bits(lin):b.cx(d[k],first[4])
        if lin.bit_count()&1:b.x(first[4])
    if out or closing>=0:
        toggle()
        for j in bits(out):b.cx(first[4],acc[j])
        b.bit_store(change,False)
        for j in bits(out):b.cx(pivot[j],change)
        if closing>=0:b.cx(pivot[closing],change)
        b.push_condition(change)
        for j in range(len(acc)):
            if j==closing:continue
            b.push_condition(members[j])
            b.cx(first[4],acc[j])
            b.pop_condition()
        b.pop_condition()
        toggle()
    b.bit_store(active,False)
    b.bit_store(active,True,control=m)
    b.push_condition(active)
    factors=[*first,d[10],d[11]]
    operands=[(factors[0],factors[1])]+[(lad[4+i],factors[i+1]) for i in range(1,5)]
    for i,(l,r) in enumerate(operands):b.init_and(l,r,lad[5+i])
    _selected_parity_ccz(b,lad[9],d[11],[v],m)
    for i in reversed(range(5)):b.del_and(*operands[i],lad[5+i])
    b.pop_condition()
    for k in reversed(range(5)):b.del_and(d[2*k],d[2*k+1],first[k])
    b.x(d)
    apply_inplace_linear(b,d,inv)

class Stream:
    def __init__(self,b,mask_at):
        self.b=b
        self.mask_at=mask_at
        self.out,self.close,self.checks=plan()
        self.regions,self.starts,self.ends=holes()
        self.acc=b.alloc_qubits(14)
        self.bits=ctrl=b.alloc_bits(4096+14*2+5)
        b.bit_store(ctrl,False)
        self.chosen=ctrl[:4096]
        self.pivot=ctrl[4096:4110]
        self.group=ctrl[4110:4124]
        self.spare=ctrl[4124:4127]
        self.busy,self.run=ctrl[-2:]
        self.x=70
    def mark(self,z,j):
        b=self.b
        flag=self.chosen[z]
        b.cx(flag,self.busy)
        b.cx(flag,self.pivot[j])
        for k in bits(self.regions[z][-1]):b.cx(flag,self.group[k])
    def step(self,d,v,m,lad,normal):
        x,b=self.x,self.b
        for z in self.starts.get(x,()):
            # Multiplication by a public nonzero scalar cannot change
            # whether the current or a future mask is zero.
            flag=self.chosen[z]
            b.bit_store(flag,True)
            b.bit_store(flag,False,control=self.busy)
            b.bit_store(flag,False,control=self.mask_at(z))
            self.mark(z,self.regions[z][2])
        if x in self.regions:
            l,r,P,F,M=self.regions[x]
            if P!=F:
                # The P wire is clean. Convert R+P to R+F, placing the old
                # F+P in P's wire and leaving F's wire clean.
                b.push_condition(self.chosen[x])
                for j in bits(M^(1<<F)):b.cx(self.acc[F],self.acc[j])
                b.cx(self.acc[P],self.acc[F])
                b.bit_store(self.pivot[P],False)
                b.bit_store(self.pivot[F],True)
                b.pop_condition()
            b.bit_store(self.run,True)
            b.cx(self.chosen[x],self.run)
            b.push_condition(self.run)
            apply_chart(b,d,v,m,lad,self.acc,self.out[x],self.close[x],
                        (self.pivot,self.group,self.spare))
            b.pop_condition()
        else:
            normal(b,d,v,m,lad)
        for z in self.ends.get(x,()):self.mark(z,self.regions[z][3])
        self.x+=1
    def free(self):
        assert self.x==4096
        self.b.bit_store(self.bits,False)
        self.b.free(self.bits)
        self.b.free(self.acc)

def install(v,folder):
    adaptive=v.Adaptive
    old=adaptive.emit_scan
    scan=adaptive.OriginalScan
    normal=scan.point_cell
    assert tuple(sorted(adaptive.geometry()['fixed_points']))==tuple(range(1,70))
    assert tuple(scan.fft_geometry()['cosets'])==tuple(range(0,4096,32))
    assert scan.F.modulus==0x1053
    logs=scan.fft_geometry()['log']
    @wraps(old)
    def run(b,D,K,masks,record,**kw):
        assert kw.get('positions',4095)==4095 and kw.get('start_index',0)==0
        def mask_at(x):
            return record.pivot if logs[x]==adaptive.geometry()['pivot_index'] else masks[logs[x]]
        s=Stream(b,mask_at)
        def each(builder,d,value,mask,ladder):
            assert b is builder and tuple(d)==tuple(D[s.x%32]) and tuple(value)==tuple(K[s.x%32])
            assert tuple(mask_at(s.x))==tuple(mask)
            s.step(d,value,mask,ladder,normal)
        scan.point_cell=each
        try:report=old(b,D,K,masks,record,**kw)
        finally:scan.point_cell=normal
        s.free()
        report.update(static_T=11*4026,quantum_helpers=24,checks=len(s.checks),
                      touched=len(s.regions),actual_T_law='44286 - checks - 6*zeros - 4*chosen_zeros - 5*untouched_zeros')
        (folder/'trace_scan.json').write_text(json.dumps(report,indent=2))
        print('trace scan',len(s.regions),len(s.checks),flush=True)
        return report
    adaptive.emit_scan=run

