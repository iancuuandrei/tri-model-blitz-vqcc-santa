# SPDX-License-Identifier: Apache-2.0
"""A second checker with independent bit columns for input words and phases.
No floating-point evaluation. Every perturbation is in memory only.
"""
import json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
import kmb as km
def sha(data):return hashlib.sha256(data).hexdigest()
ADDR=1219
ALL=(1<<ADDR)-1
MASK=[sum(((a>>j)&1)<<a for a in range(ADDR)) for j in range(11)]
def verify(circuit,required,edits=(),prefix=None,save=None):
    if circuit.num_qubits>128:raise ValueError('width')
    q=[*MASK,*([0]*117)]
    z=[0]*128
    for bit in range(35):z[11+bit]=1<<bit
    initial=z.copy()
    layout=circuit.register_data
    assert [a.id for a in layout['selection']]==list(range(11))
    for k in range(5):assert [v.id for v in layout[f'word_{k}']]==list(range(11+7*k,18+7*k))
    phases={};ccx=0
    # For appended mutations the entire original prefix is identical.
    # Fork a checked snapshot, including the independent sign dictionary.
    # A dropped phase is in the middle and always gets a full replay.
    if prefix is not None:
        assert all(i==-1 for i,_ in edits)
        q,z,phases,ccx=prefix
        q=q.copy();z=z.copy();phases=phases.copy();values=[]
    else:values=str(circuit).splitlines()
    for i,op in edits:
        if i==-1:values.extend(op.splitlines())
        else:values[i]=op
    for row in values:
        parts=row.split()
        if not parts or parts[0] in ('REGISTER','APPEND_TO_REGISTER'):continue
        op,*args=parts
        if op=='HMR':
            x=int(args[0][1:]);m=args[1]
            if x<46 or z[x] or m in phases:raise ValueError('measurement')
            phases[m]=q[x];q[x]=0
        elif op in ('Z','CZ','NEG'):
            if args[-2]!='if' or args[-1] not in phases:raise ValueError('guard')
            term=ALL
            for w in args[:-2]:
                i=int(w[1:])
                if z[i]:raise ValueError('word control')
                term&=q[i]
            phases[args[-1]]^=term
        elif op in ('CCX','CX','X'):
            if 'if' in args:raise ValueError('conditional')
            idx=[int(x[1:]) for x in args]
            if len(set(idx))!=len(idx):raise ValueError('alias')
            src=ALL
            for i in idx[:-1]:
                if z[i]:raise ValueError('word control')
                src&=q[i]
            q[idx[-1]]^=src
            ccx+=int(op=='CCX')
        else:raise ValueError('whitelist')
    if q[:11]!=MASK:raise ValueError('selection')
    if any(q[46:]):raise ValueError('scratch')
    if any(phases.values()):raise ValueError('phase')
    if q[11:46]!=required or z!=initial:raise ValueError('output')
    if save is not None:save.extend([q.copy(),z.copy(),phases.copy(),ccx])
    return ccx,len(phases)
def run(name):
    folder=Path(name)
    receipt=json.loads(Path(name+'.receipt.json').read_text())
    archive=Path(name+'.zip')
    assert sha(archive.read_bytes())==receipt['zip_sha256']
    with zipfile.ZipFile(archive) as z:
        assert len(z.infolist())==16 and z.testzip() is None
        for p,h in receipt['sha256'].items():assert sha(z.read('dfthcsos/'+p))==sha((folder/p).read_bytes())==h
    words=np.load(folder/'submission.npz')['angle_words']
    assert words.shape==(ADDR,75) and 0<=words.min()<=words.max()<=127
    tests=[];total=0;hmrs=0
    for k in range(15):
        d=words[:,k*5:k*5+5]^(words[:,k*5-5:5*k] if k else 0)
        required=[sum(((int(v)>>j)&1)<<i for i,v in enumerate(d[:,u])) for u in range(5) for j in range(7)]
        c=km.Circuit.from_file(folder/f'angle_k_{k}.kmb',format='kmb')
        prefix=[]
        ccx,n=verify(c,required,save=prefix);total+=ccx;hmrs+=n
        lines=str(c).splitlines()
        # The first CZ on an output product may be zero on a specific
        # address. Pick a correction whose removal actually changes the sign.
        m=next(s.split()[2] for s in lines if s.startswith('HMR '))
        bad=[('word control','CX q11 q12\nCX q11 q12'),('output','X q12'),
             ('scratch','X q46'),('selection','X q0'),('phase',f'NEG if {m}'),
             ('whitelist','Z_POW q0 0.125'),('measurement',f'HMR q46 {m}')]
        bad.extend([('word control','CX q11 q0'),('word control','CCX q2 q11 q12'),
                    ('word control',f'Z q11 if {m}'),('word control',f'CZ q0 q45 if {m}'),
                    ('alias','CCX q1 q1 q11'),('guard','Z q1 if b9999999'),
                    ('conditional',f'X q0 if {m}'),('measurement','HMR q11 b9999998')])
        assert len(bad)==15
        for reason,s in bad:
            try:verify(c,required,[(-1,s)],prefix=prefix)
            except ValueError as ex:assert str(ex)==reason
            else:raise RuntimeError('negative accepted')
        for i,s in enumerate(lines):
            if s.startswith(('CZ ','Z ')):
                try:verify(c,required,[(i,'')])
                except ValueError as ex:
                    assert str(ex)=='phase'
                    tests.append(dict(k=k,ccx=ccx,hmr=n,dropped_correction=i,negative_rejections=len(bad)+1))
                    break
        else:raise RuntimeError('missing a sensitive correction')
        print(name,k,ccx,n,'16/16 rejected',flush=True)
    stats=json.loads(Path(name+'.proof.json').read_text())
    assert total==stats['ccx_per_pass']
    return dict(name=name,ccx=total,hmr=hmrs,mutations_rejected=sum(x['negative_rejections'] for x in tests),results=tests)
if __name__=='__main__':
    for name in sys.argv[1:]:
        report=run(name)
        assert report['mutations_rejected']==240
        Path(name+'.negative.json').write_text(json.dumps(report,indent=2)+'\n')
