# SPDX-License-Identifier: Apache-2.0
"""Select gauge loans by a whole-generator allocation trace, extending Syed Asad Ali's gauge carrier."""
import json
from pathlib import Path

def install(real,receipt):
    import gauge_park_lender as gl
    import parked_scale_phase as psp
    from tower_inverse import kernel,phase_product
    C=gl.GaugeCarrier;L=gl.GaugeLender
    real=set(real);rows=[];park0,unpark0,repay0,alloc0=C.park,C.unpark,psp.repay_parked_scale,L.alloc_qubits
    def emit():Path(receipt).write_text(json.dumps(rows,indent=1)+'\n')
    def park(self,unit,label=''):
        assert self.anchor is None and self.b.idle and not self.b.enabled
        assert len(unit)==12 and not set(unit)&set(self.other) and self.flag not in set(unit)
        row=dict(index=len(rows),label=label,real=len(rows) in real,peak=self.b.builder.num_allocated_qubits,allocation_sites=0,phases=0)
        rows.append(row);self.b.active_gauge_trace=row
        if row['real']:return park0(self,unit,label)
        self.anchor=unit;self.mask='virtual';self.parks+=1;self.events.append(('park',label))
    def unpark(self,label=''):
        row=self.b.active_gauge_trace;assert self.anchor is not None
        if row['real']:unpark0(self,label)
        else:
            assert self.b.idle and not self.b.enabled
            self.anchor=None;self.mask=None;self.unparks+=1;self.events.append(('unpark',label))
        self.b.active_gauge_trace=None;emit()
    def allocate(self,count):
        row=getattr(self,'active_gauge_trace',None)
        if row is not None:
            row['peak']=max(row['peak'],self.builder.num_allocated_qubits+count)
            row['allocation_sites']+=1
        return alloc0(self,count)
    def repay(builder,carrier,target,mask,label=''):
        row=carrier.b.active_gauge_trace;row['phases']+=1
        if row['real']:return repay0(builder,carrier,target,mask,label)
        assert carrier.anchor is not None and len(target)==len(carrier.anchor)==len(mask)==12
        phase_product(builder,target,carrier.anchor,mask,kernel(12));builder.free(mask)
        carrier.parked_phase_payments=getattr(carrier,'parked_phase_payments',0)+1;carrier.events.append(('pay_parked_scale',label))
    C.park,C.unpark,psp.repay_parked_scale,L.alloc_qubits=park,unpark,repay,allocate
