import time; t=time.time()
import numpy as np
print('numpy import %.1fs'%(time.time()-t), flush=True)
import kickmix as km
print('kickmix import %.1fs'%(time.time()-t), flush=True)
print([a for a in dir(km.CircuitBuilder) if not a.startswith('_')])
print([a for a in dir(km) if not a.startswith('_')])
b=km.CircuitBuilder(); s=b.create_quantum_register(3,'selection'); w=b.create_quantum_register(2,'word_0'); a=b.alloc_qubits(2)
b.x(s[0]); b.init_and(s[0],s[1],a[0]); b.cx(a[0],w[1]); b.del_and(s[0],s[1],a[0]); b.x(s[0])
c=b.finish_circuit(); print(str(c)); print(c.num_qubits, c.operation_statistics())
