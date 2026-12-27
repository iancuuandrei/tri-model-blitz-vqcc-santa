# SPDX-License-Identifier: Apache-2.0
"""Independent ANF proof checker. Reject any target control and any unsupported phase."""
from pathlib import Path
import numpy as np
import kickmix as km
import hashlib,json,sys
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def prove(root):
    p=Path(root)
    z=np.load(p/'submission.npz')
    q=z['angle_words']
    n=q.shape[0]
    assert n==76+np.prod(z['U'].shape[:2]) and q.shape==(n,75)
    data=json.loads(Path(root+'.proof.json').read_text())
    sel=(n-1).bit_length()
    addr=(np.arange(n)[:,None]>>np.arange(sel))&1
    def encode(matrix):
        return [int.from_bytes(col.tobytes(),'little') for col in np.packbits(matrix,axis=0,bitorder='little').T]
    selected=encode(addr)
    ones=(1<<n)-1
    report=[]
    J=data['words']
    padded=np.pad(q,((0,0),(0,(-75)%J)))
    assert len(data['loaders'])==(74+J)//J and not data['synthetic']
    for k in range((74+J)//J):
        f=p/f'angle_k_{k}.kmb'
        expected=data['loaders'][k]
        assert sha(f)==expected['sha256']
        c=km.Circuit.from_file(f,format='kmb')
        nr=c.num_qubits
        assert nr<=128
        regs=c.register_data
        b=len(regs['word_0'])
        assert [x.id for x in regs['selection']]==list(range(sel))
        for j in range(J):assert [x.id for x in regs[f'word_{j}']]==list(range(sel+b*j,sel+b*(j+1)))
        bound=sel+J*b
        # The target may never be read. Therefore every incoming bit survives with
        # coefficient one, and constants alone suffice to prove the XOR action.
        v=selected+[0]*(nr-sel)
        ccx=0
        measurements={}
        corrected=0
        for row in str(c).splitlines():
            if not row:continue
            g,*args=row.split()
            if g in ('REGISTER','APPEND_TO_REGISTER'):continue
            if g=='HMR':
                x,m=args
                idx=int(x[1:])
                assert idx>=bound and m not in measurements
                measurements[m]=v[idx];v[idx]=0
                continue
            phase=g in ('Z','CZ','NEG')
            assert phase or g in ('CX','CCX','X')
            if phase:
                assert args[-2]=='if'
                tag=args[-1]
                assert tag in measurements
                args=args[:-2]
            wires=[int(token[1:]) for token in args]
            assert len(set(wires))==len(wires)
            controls=wires if phase else wires[:-1]
            assert not any(sel<=i<bound for i in controls)
            values=ones
            for i in controls:values&=v[i]
            if phase:
                measurements[tag]^=values
                corrected+=int(values!=0)
            else:
                v[wires[-1]]^=values
                ccx+=int(g=='CCX')
        delta=padded[:,k*J:k*J+J]^(padded[:,k*J-J:k*J] if k else 0)
        expected_bits=encode(((delta[...,None]>>np.arange(b))&1).reshape(n,-1))
        assert v[:sel]==selected
        assert v[sel:bound]==expected_bits
        assert not any(v[bound:]) and not any(measurements.values())
        assert ccx==expected['ccx'] and len(measurements)==expected['measurements']
        rec=dict(k=k,input_bits=J*b,addresses=n,ccx=ccx,independent_measurements=len(measurements),
                 nonzero_correction_terms=corrected,word_controls=0,rotation_count=0,clean=True,full_xor=True)
        print(root,rec,flush=True)
        report.append(rec)
    assert sum(z['ccx'] for z in report)==data['ccx_per_pass']
    Path(root+'.independent.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    assert __debug__
    for f in sys.argv[1:]:prove(f)

