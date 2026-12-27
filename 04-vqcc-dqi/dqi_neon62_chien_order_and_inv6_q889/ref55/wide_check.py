# SPDX-License-Identifier: Apache-2.0
"""Exercise all pairs of 12-bit halves. Independent long multiplication
generates the expected reciprocal, used in a phase probe at the midpoint.
"""
from pathlib import Path
import numpy as np
import struct,json,subprocess,sys
import test17 as t
blocks=Path('stack/conf_build/dqi_source/src/controller_work/after_v3/blocks').resolve()
sys.path[:0]=[str(blocks/'v5_cubic_phase20'),str(blocks)]
sys.path.extend(sorted({str(p.parent) for p in blocks.parents[1].rglob('*.py')}))
from provision import sha
def mul(x,y):
    r=np.zeros(np.broadcast_shapes(x.shape,y.shape),np.uint32)
    for i in range(12):
        r^=(y>>i&1)*x
        x=(x<<1)^((x>>11)*0x1053)
    return r
def prepare():
    b=t.km.CircuitBuilder()
    a=b.create_quantum_register(12,'S0')
    h=b.create_quantum_register(12,'S1')
    x=t.km.array([*a,*h])
    rec=t.pk.gf24_inverse_deferred_169(t.A,b,x)
    b.z(x[0]);b.z(x[17])
    t.pk.gf24_inverse_closed_231(t.A,b,x)
    t.A.repay_source_masks(b,x,rec)
    circ=b.finish_circuit()
    assert circ.num_qubits<=72
    path=Path('tmp/wide.kmb')
    circ.to_file(str(path),format='kmb')
    print(circ.num_qubits,len(circ),circ.operation_statistics().num_toffoli_like,flush=True)
    iv=np.array([0]+[t.A.FIELD.invert(x) for x in range(1,4096)],dtype=np.uint32)
    assert np.all(mul(iv,np.arange(4096,dtype=np.uint32))[1:]==1)
    f=Path('tmp/wide.bin')
    with f.open('wb') as g:
        g.write(b'DQIB'+struct.pack('<4I',1<<24,2,0,12))
        for st in range(0,1<<24,1<<18):
            ar=np.arange(st,st+(1<<18),dtype=np.uint32)
            x,y=ar&4095,ar>>12
            n=mul(x,x)^mul(x,y)^mul(np.uint32(2048),mul(y,y))
            z=mul(x^y,iv[n])|(mul(y,iv[n])<<12)
            q=np.empty((len(x),5),dtype=np.uint8)
            q[:,:4]=ar.view(np.uint8).reshape(-1,4)
            q[:,1]&=15
            q[:,2:4]=y.astype('<u2').view(np.uint8).reshape(-1,2)
            q[:,4]=(z^(z>>17))&1
            g.write(q.tobytes())
    return path,f
if __name__=='__main__':
    path,f=prepare()
    run=subprocess.run([sys.argv[1],'verify',str(path),str(f)],check=True,text=True,capture_output=True)
    report=json.loads(run.stdout);print(report,flush=True)
    assert report['shots']==1<<24 and report['value_errors']==report['phase_errors']==0
    report.update(input_sha256=sha(f),circuit_sha256=sha(path),probe='reciprocal bits 0 XOR 17 at midpoint',scope='every input, sampled measurement masks')
    Path('receipts/inv24_roundtrip.json').write_text(json.dumps(report,indent=2))

