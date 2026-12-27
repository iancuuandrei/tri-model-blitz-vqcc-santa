# SPDX-License-Identifier: Apache-2.0
"""Attribute every compiler Toffoli and HMR to its complete operation path."""
import os,sys,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
def install(trace):
    import kickmix as km
    cls=trace.Meter
    events=[]
    def factory(kind):
        def event(self,*a,**kw):
            st=self.stages[-1]['stage']
            if st in ('converter','converter_return') and not any(isinstance(v,km.b) for v in a[:3]):
                f=sys._getframe(1)
                path=[]
                while f:
                    nm=f.f_code.co_name
                    if nm=='fwalk_fused' or nm=='walk_packed':
                        nm+=str(f.f_locals['n'])
                    path.append((nm,f.f_lineno))
                    if nm=='finish_map':break
                    f=f.f_back
                nq=self.b.num_allocated_qubits
                arglen=max([1]+[len(z) for z in a if hasattr(z,'__len__')])
                row=[st,kind,nq,arglen,list(reversed(path))]
                if events and events[-1][:-1]==row:
                    events[-1][-1]+=arglen
                else:events.append(row+[arglen])
            return getattr(self.b,kind)(*a,**kw)
        return event
    for op in ('ccx','cswap','ccz','hmr','init_and','del_and'):
        setattr(cls,op,factory(op))
    stage=cls.stage
    def mark(self,label):
        if label=='synthesis_return':
            (ROOT/'stack/events.json').write_text(json.dumps(events,separators=(',',':')))
        return stage(self,label)
    cls.stage=mark

def isolate(V7,trace,km,a):
    import inspect
    install(trace)
    if not os.getenv('MEASURE_ONLY'): return
    fn=V7.emit
    for _ in range(8):
        names=inspect.getclosurevars(fn).nonlocals
        if 'run' in names:break
        fn=names['native']
    run=names['run']
    b=trace.Meter(km.CircuitBuilder(),a.out)
    b.set_max_qubits(889)
    D=[b.create_quantum_register(12,'D'+str(i)) for i in range(36)]
    N=[b.create_quantum_register(12,'N'+str(i)) for i in range(35)]
    pad=b.create_quantum_register(13,'pad')
    b.stage('converter')
    state=run(b,D,N)
    b.stage('converter_return')
    run(b,D,N,True,state)
    b.stage('synthesis_return')
    c=b.finish_circuit()
    print('meter check',c.operation_statistics().num_toffoli_like,c.num_qubits,b.stages,flush=True)
    sys.exit(0)
