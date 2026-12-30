# SPDX-License-Identifier: Apache-2.0
"""R36 leaf installation. Only registers from the public source schedule
are used. No assumptions on error weights or particular input words."""
from collections import Counter
import json
from pathlib import Path
import leaf36
def schedule():
    # A row gives the consumer of the ticket, either a later narrow
    # input/output or a norm rebuilt in the very same caller.
    rows=[]
    def add(key,kind,account):
        rows.append((key,kind,account))
    def pivot(i,field,kind):
        add('S1.pivot.%02d.'%i+field,kind,'p%d'%i)
    def second(i,field,kind):
        add('S1.second.%02d.'%i+field,kind,'x%d'%i)
    for k in range(1,17):
        pivot(k,'open','opposite_out' if k<16 else 'same_in')
        if k>=3:second(k,'open','opposite_out')
    def half(k,up,field,kind):
        z='S3.'+('upper' if up else 'lower')+'.%02d'%k
        add(z+'.'+field,kind,z)
    for k in range(8):
        half(k,True,'first','same_in')
        half(k,False,'first','same_in')
    add('S3.leaf','phase6_in','leaf')
    for k in range(7,0,-1):half(k,True,'second','same_in')
    for k in reversed(range(8)):
        label='S3.cell.%02d'%k
        add(label+'.u','same_in',label)
        add(label+'.v','npclose',label)
    for k in range(8):
        half(k,True,'reentry','same_in')
        half(k,False,'reentry','same_in')
    add('S3.leaf.kept','kept','leaf')
    for k in reversed(range(8)):
        half(k,False,'stream','recover_gated')
        half(k,True,'stream','recover_gated')
    for i in range(33):add('S2.%02d'%i,'npclose','s%d'%i)
    for k in range(16,0,-1):
        if k>=3:
            second(k,'undo','phase6_out')
            second(k,'kept','kept')
        if k!=16:pivot(k,'undo','opposite_out')
        pivot(k,'finish','recover_gated')
    assert len(rows)==195
    return rows
class Adapter:
    def __init__(self,b):
        self.b=b
    def alloc(self,n):
        assert n==1
        return self.b.alloc_qubits(1)[0]
    def cx(self,x,y):self.b.cx(x,y)
    def ccx(self,x,y,z):self.b.ccx(x,y,z)
    def hmr(self,q):
        import kickmix as km
        m=self.b.alloc_bits(1)
        self.b.hmr(q,m[0])
        self.b.free(km.array([q]))
        return [m]
    def pay_z(self,m,x):self.b.cz(m[0],x)
    def pay_cz(self,m,x,y):self.b.ccz(m[0],x,y)
    def settle(self,records):
        for m in records:self.b.free(m)
class Router:
    def __init__(self,old):
        self.old=old
        self.rows=schedule();self.idx=0;self.after={};self.local=None
        self.counts=Counter();self.log=[];self.peak=0
    def narrow(self,b,x,keep=False):
        assert len(x)==6 and self.local is None
        index=self.idx
        key,kind,account=self.rows[index]
        self.idx+=1
        assert keep==(kind=='kept'),(index,key,keep)
        live=b.num_allocated_qubits
        assert live+6<=889
        s=Adapter(b)
        prev=self.after.pop(account,None)
        self.log.append([index,key,kind,account,live,prev[0] if prev else None])
        if prev is not None and prev[1]=='in':leaf36.pay(s,x,prev[2])
        # Preserve the 14 outer zero-payment hooks and all 15 retained
        # three-bit children unchanged. None receives an unpaid sign inside
        # its optional conditional section.
        if kind in ('phase6_out','kept'):
            assert not (kind=='kept' and prev) or index==86
            result=self.old(b,x,keep)
            if prev is not None and prev[1]=='out':leaf36.pay(s,x,prev[2])
            self.counts[kind]+=1
            return result
        debt=leaf36.inplace15(s,x)
        if prev is not None and prev[1]=='out':leaf36.pay(s,x,prev[2])
        if kind in ('same_in','phase6_in','opposite_out'):
            self.after[account]=(index,'out' if kind=='opposite_out' else 'in',debt)
        else:
            assert kind in ('npclose','recover_gated')
            self.local=(index,debt)
        self.peak=max(self.peak,len(self.after)+(self.local is not None))
        self.counts['new']+=1
        assert b.num_allocated_qubits==live
        masks=b.alloc_bits(6);b.bit_store(masks,False)
        return masks[:3],masks[3:]
    def settle_local(self,b,x):
        assert len(x)==6 and self.local is not None
        idx,debt=self.local
        assert idx+1==self.idx
        leaf36.pay(Adapter(b),x,debt)
        self.local=None
        self.counts['restored']+=1
    def finish(self,dest):
        assert not self.after and self.local is None and self.idx==195
        assert self.counts==dict(new=166,kept=15,phase6_out=14,restored=73),self.counts
        t=dict(orders=self.log,peak_seven_mask_groups=self.peak,counts=self.counts)
        Path(dest).write_text(json.dumps(t,indent=2)+'\n')
        return t
def install():
    global driver
    import kernel19,lift64
    assert lift64.inverse20 is kernel19.narrow19
    driver=Router(kernel19.narrow19)
    kernel19.narrow19=driver.narrow
    lift64.inverse20=driver.narrow
    return driver
def pay_local(b,c):
    driver.settle_local(b,c)
