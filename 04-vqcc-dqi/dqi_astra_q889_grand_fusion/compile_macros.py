# SPDX-License-Identifier: Apache-2.0
"""Emit local inverse macro IR for the width replay and certified substitutions."""
from test_arithmetic import root,km,compact_inverse_twelve_61,fresh59,nn
from neon_kernels import inverse_twelve_deferred_61
import sys
from test_arithmetic import src
sys.path.insert(0,str(src/'after_v3/k24'))
import last_return_retained_norm as last
import json

def emit(name,f,mode):
    b=km.CircuitBuilder()
    x=b.create_quantum_register(12,'x')
    r=f(b,x)
    if mode=='fresh': live,mask=list(r),[]
    elif mode=='keep': live,mask=list(r[1]),[*r[0][0],*r[0][1]]
    else: live,mask=[],[*r[0],*r[1]]
    c=b.finish_circuit()
    file=root/'macros'/(name+'.kmb')
    c.to_file(str(file),format='kmb')
    return dict(name=name,inputs=[q.id for q in x],live=[q.id for q in live],mask=[m.id for m in mask],
                T=c.operation_statistics().num_toffoli_like,Q=c.num_qubits)
if __name__=='__main__':
    out=root/'macros'
    out.mkdir(exist_ok=True)
    records=[emit('fresh61',compact_inverse_twelve_61,'fresh'),emit('fresh59',fresh59,'fresh'),
             emit('defer66',nn.inverse_twelve_deferred,'defer'),emit('defer61',inverse_twelve_deferred_61,'defer'),
             emit('keep66',last.inverse_twelve_keep_child,'keep'),
             emit('keep61',lambda b,w:inverse_twelve_deferred_61(b,w,keep_child=True),'keep')]
    print(records)
    (out/'interfaces.json').write_text(json.dumps({row['name']:row for row in records},indent=2))
