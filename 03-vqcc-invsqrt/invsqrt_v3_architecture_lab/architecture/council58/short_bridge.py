# SPDX-License-Identifier: Apache-2.0
"""Join two gate-level m=6 modules with an explicitly numerical, unpriced
middle. Check both KMX programs independently over all reachable states.
The numerical conversion is NOT a KMX gate and is NOT free.
"""
from short_end import *
from short_front import build_front
from audit_cost import count
from branches import proof_batch,B

FOLDER=HERE/'m6_0'
def generate():
    rec=json.loads((FOLDER/'front.json').read_text())
    c,p,live=build_front()
    pivot=len(core.K.kmx_text(c,list(range(22))).splitlines())-23
    assert p==rec['physical_P_wires'] and live==rec['dirty_after_P']
    c.ops.extend(c.rev(c.ops))
    pre=FOLDER/'front_roundtrip.kmx'
    assert core.K.kmx_text(c,list(range(22))).encode()==pre.read_bytes()
    cfg=json.loads((HERE/'body_select0.json').read_text())
    end,cost=make(cfg,high_t=False)
    post=FOLDER/'back_without_t.kmx'
    post.write_bytes(core.K.kmx_text(end,list(range(21))+list(range(23,32))).encode())
    assert count(post)['expected']==cost['arithmetic']==511.5
    return pre,post,pivot,rec,cost

def extract(s,ws):
    y=np.zeros(s.n,np.int64)
    for i,w in enumerate(ws):y|=B.unpack_bits(s.q[w],s.n).astype(np.int64)<<i
    return y
def signed(x,n):
    return (x^(1<<(n-1)))-(1<<(n-1))
def join(quick,clean=False,use_u5=False):
    clean=clean or use_u5
    if clean:
        name='u5_front' if use_u5 else 'clean_front'
        rec=json.loads((FOLDER/(name+'.json')).read_text())
        pre=FOLDER/(name+'.kmx');post=FOLDER/'back_without_t.kmx'
        assert hashlib.sha256(pre.read_bytes()).hexdigest()==rec['kmx_sha256']
        pivot=rec['split_op'];doc=dict(physical_P_wires=rec['P'],free_after_P=rec['free'])
        assert len(doc['free_after_P'])==6
    else:
        pre,post,pivot,doc,cost=generate()
    first,_,xq,nq=B.load(pre);end,_,iq,qi=B.load(post)
    assert nq==qi==35
    ref=cache();db=front(0);t,q,c3=formula(0)
    f=((q+np.minimum(c3,60)+1)&~1)+(t&1)
    assert all_pairs(f)==0
    intervals=128*t+f
    assert np.min(intervals[2:]-intervals[:-2])>126
    out=np.empty(65536 if quick else N,np.int64)
    total=0;worst=1<<62;ratio=0;proofs=[None,None]
    for start in range(0,len(out),262144):
        sl=slice(start,min(start+262144,len(out)))
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        a=B.BitSim(first,rows=x,num_qubits=nq,x_qubits=xq,outcome='zero')
        a.run(stop=pivot)
        p=signed(extract(a,doc['physical_P_wires']),20)
        v=extract(a,range(16,22));k=extract(a,range(22,25 if clean else 26))
        target_k=np.minimum(7,db[sl]['k']) if clean else db[sl]['k']
        assert np.array_equal(p,db[sl]['p']) and np.array_equal(k,target_k)
        assert np.array_equal(v,db[sl]['q'].astype(np.int64)-64)
        assert not extract(a,doc['free_after_P']).any()
        # Missing middle in software only. Check P recovery from U alone.
        u=2*p+f[(p>>6)+8192]
        assert u.min()>=-(1<<20) and u.max()<(1<<20)
        for b in (0,1):
            ix=np.flatnonzero((u&1)==b);w=u[ix]
            sub=np.searchsorted(intervals[b::2],w,'right')-1
            r=2*sub+b
            assert np.all(sub>=0) and np.array_equal((w-f[r])//2,p[ix])
        rows=(u&((1<<21)-1))|(v<<21)|(np.minimum(k,7)<<27)
        out[sl]=rows
        b=B.BitSim(end,rows=rows,num_qubits=qi,x_qubits=iq,outcome='zero')
        b.run();a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        assert b.x_restored() and b.scratch_clean() and not b.dirty
        target,tol=reference(x)
        assert np.array_equal(tol,ref[sl]['tol'])
        err=(a.phase_units()+b.phase_units()-target).view(np.int64)
        slack=tol-np.abs(err)
        if int(slack.min())<worst:worst=int(slack.min());wx=start+int(slack.argmin())+1
        ratio=max(ratio,float(np.max(np.abs(err)/tol)))
        for j,(path,inp) in enumerate(((pre,x),(post,rows))):
            proof=proof_batch(path,inp,{})
            assert proof.pop('domain')==len(x)
            proof.pop('seconds')
            if proofs[j] is None:proofs[j]=proof
            else:assert proof==proofs[j]
        total+=len(x)
    assert len(np.unique(out))==total and worst>0
    print('checked',total,'margin',worst,'worst',wx,flush=True)
    if quick:return
    assert total==N and worst==28958391
    front_cost=count(pre);back_cost=count(post)
    assert front_cost['phases']['direct_t']==1 and back_cost['phases']==dict(arbitrary=33,clifford=1)
    combined=front_cost['expected']+back_cost['expected']
    output=dict(complete_circuit=False,peak_per_block=35,domain=total,distinct_back_inputs=total,
        margin=worst,worst_margin_x=wx,max_error_ratio=ratio,front=front_cost,back=back_cost,
        proofs=proofs,front_split_operation=pivot,front_wires=doc['physical_P_wires'],
        arithmetic_two_blocks=combined,phase=objective(worst),strict_budget_remaining=58000/35-combined-objective(worst),
        unpriced=['convert P to U and invert the map','erase/recover three residues and high k with phase repayment',
                  'compose registers, ancillary workspace and the two adjoints'],
        scope='Numerical bridge, two separately parsed KMX programs, complete reference comparison. No score for the unfinished combination.')
    if clean:
        output.update(clean_front_wires=doc['free_after_P'],unpriced=[
          'reversible P to U arithmetic, inverse, its own work wires and measurement phases'])
    print(output,flush=True)
    save('m6_0/u5_bridge.json' if use_u5 else 'm6_0/clean_bridge.json' if clean else 'm6_0/bridge.json',output)
if __name__=='__main__':join('--quick' in sys.argv,'--clean' in sys.argv,'--u5' in sys.argv)
