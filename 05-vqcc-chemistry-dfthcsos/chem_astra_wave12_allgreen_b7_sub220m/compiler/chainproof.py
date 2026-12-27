# SPDX-License-Identifier: Apache-2.0
"""Exact two-sided sequential transition checker on serialized KMB.

All address columns are bitsets. Only unconditional data operations are
allowed. A measurement has its own independent binary phase coefficient.
"""
from prove import parse,sha,km,cols,Path,json,np,sys
def simulate(gates,A,source,goal,width):
    full=(1<<A)-1;ns=(A-1).bit_length();rest=ns+len(source)
    if not rest<=width<=128:raise ValueError('width')
    addr=[int.from_bytes(np.packbits((np.arange(A)>>k)&1,bitorder='little'),'little')for k in range(ns)]
    q=addr+list(source)+[0]*(width-rest)
    n=controls=wordcc=0;phases={}
    for op,w,c in gates:
        if len(set(w))!=len(w):raise ValueError('alias')
        if any(j<0 or j>=width for j in w):raise ValueError('range')
        if op in ('CX','X','CCX'):
            if c is not None:raise ValueError('guarded data')
            if len(w)!={'CX':2,'X':1,'CCX':3}[op]:raise ValueError('arity')
            v=full
            for j in w[:-1]:
                v&=q[j]
                if ns<=j<rest:
                    controls+=1;wordcc+=int(op=='CCX')
            q[w[-1]]^=v
            n+=int(op=='CCX')
        elif op=='HMR':
            if len(w)!=1 or w[0]<rest or c in phases or c is None:raise ValueError('measurement')
            phases[c]=q[w[0]];q[w[0]]=0
        elif op in ('NEG','CZ','Z'):
            if c not in phases:raise ValueError('guard')
            if len(w)!={'NEG':0,'CZ':2,'Z':1}[op]:raise ValueError('arity')
            v=full
            for j in w:v&=q[j]
            phases[c]^=v
        else:raise ValueError('unsupported')
    if q[:ns]!=addr:raise ValueError('selection')
    if any(q[rest:]):raise ValueError('workspace')
    if any(phases.values()):raise ValueError('phase')
    if q[ns:rest]!=goal:raise ValueError('transition')
    return n,len(phases),controls,wordcc

def run(name):
    p=Path(name);z=np.load(p/'submission.npz');prior=json.loads(Path(name+'.compile.json').read_text())
    J=prior['J'];A=len(z['angle_words']);assert z['brot']==7 and 1024<A<=2048
    batches=np.pad(z['angle_words'].astype(np.int64),((0,0),(0,(-75)%J))).reshape(A,-1,J)
    src=[0]*(7*J);entries=[]
    for k,batch in enumerate(batches.transpose(1,0,2)):
        dst=cols(batch,7)
        file=p/f'angle_k_{k}.kmb'
        circuit=km.Circuit.from_file(file,11,7,J)
        assert sha(file)==prior['loaders'][k]['sha256']
        assert 0<max(circuit.num_bits,circuit.num_qubits)<=699049
        width=circuit.num_qubits
        gates=parse(circuit)
        f=simulate(gates,A,src,dst,width)
        g=simulate(gates,A,dst,src,width)
        assert f==g and f[0]==circuit.operation_statistics().num_toffoli_like==prior['loaders'][k]['ccx']
        ccx,meas,ctrl,wcc=f
        m=next(v for op,q,v in gates if op=='HMR')
        first=11+J*7
        tests=[('transition',('X',(11,),None)),('transition',('CX',(0,first-1),None)),
               ('transition',('CCX',(0,1,11),None)),('workspace',('X',(first,),None)),
               ('selection',('X',(10,),None)),('selection',('CX',(1,0),None)),
               ('phase',('NEG',(),m)),('phase',('Z',(0,),m)),('phase',('CZ',(1,2),m)),
               ('unsupported',('Z_POW',(0,),None)),('measurement',('HMR',(first,),m)),
               ('measurement',('HMR',(11,),meas+5)),('alias',('CX',(0,0),None)),
               ('guard',('CZ',(0,1),meas+20)),('guarded data',('CX',(0,1),m)),
               ('arity',('CCX',(0,2),None)),('range',('X',(width,),None)),
               ('measurement',('HMR',(0,),meas+7)),('workspace',('CX',(4,first),None))]
        rejected=[]
        for i,(reason,extra) in enumerate(tests):
            a,b=(src,dst) if i%2==0 else (dst,src)
            try:simulate(gates+[extra],A,a,b,width)
            except ValueError as ex:
                if str(ex)!=reason:raise
                rejected.append(reason)
            else:raise RuntimeError('negative accepted')
        for h,(op,q,v) in enumerate(gates):
            if op!='CZ':continue
            try:simulate(gates[:h]+gates[h+1:],A,dst,src,width)
            except ValueError as ex:
                if str(ex)!='phase':raise
                rejected.append('dropped CZ');break
        assert len(rejected)==20
        entries.append(dict(k=k,sha256=sha(file),addresses=A,forward=True,reverse=True,ccx=ccx,hmr=meas,
                       qubits=width,classical_bits=circuit.num_bits,max_id=max(width,circuit.num_bits)-1,ops=len(circuit),selection_restored=True,workspace_clean=True,
                       phase_coefficients_zero=True,z_pow=0,word_controls=ctrl,ccx_word_controls=wcc,mutations_rejected=rejected))
        print(k,'both directions',A,ccx,meas,width,ctrl,'20/20 rejected',flush=True)
        src=dst
    stats=dict(contract='sequential',J=J,loaders=entries,negative_rejections=sum(len(e['mutations_rejected']) for e in entries),
               ccx_per_pass=sum(e['ccx'] for e in entries),width=max(e['qubits'] for e in entries),
               submission_npz_sha256=sha(p/'submission.npz'))
    assert len(entries)==(75+J-1)//J and stats['negative_rejections']==20*len(entries)
    Path(name+'.proof.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
