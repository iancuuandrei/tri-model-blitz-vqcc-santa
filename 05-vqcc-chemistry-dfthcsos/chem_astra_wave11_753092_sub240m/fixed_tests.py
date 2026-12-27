# SPDX-License-Identifier: Apache-2.0
"""Second, fixed mutation suite. Place beside proof.py and best.zip, run in that directory."""
from proof import parse,table,vec
import numpy as np
from pathlib import Path
import zipfile,json,io
def replay(raw,k,left,right,B,J):
    ops,nq,nb=parse(raw,J,B);n=len(left)
    lhs=table(left,B);rhs=table(right,B)
    initial=[vec((np.arange(n)>>i)&1) for i in range(11)]
    base=[v|(v<<n)for v in initial]
    start=base+[u|(v<<n)for u,v in zip(lhs,rhs)]+[0]*(nq-11-B*J)
    want=base+[v|(u<<n)for u,v in zip(lhs,rhs)]+[0]*(nq-11-B*J)
    allbits=(1<<(2*n))-1
    # Positions to be mutated are selected solely by the baseline trace,
    # before any mutated run. Include exclusively nonzero guarded phases.
    phase=[];targets=[];first=[]
    def execute(program,trace=False):
        q=start.copy();sign=[0]*nb
        for i,(op,a,b,t,m)in enumerate(program):
            if op==33:
                if trace and 11<=a<11+B*J and q[a] and len(first)<5:first.append(i)
                q[b]^=q[a]
            elif op==49:
                if trace and 11<=t<11+B*J and q[a]&q[b] and len(targets)<5:
                    if B==7 or ((t-11)%8!=7 and t not in (35,43,51)):targets.append(i)
                q[t]^=q[a]&q[b]
            elif op==17:q[a]^=allbits
            elif op==80:sign[m]=q[a];q[a]=0
            elif op==160:
                if trace and (q[a]&q[b]) and len(phase)<5:phase.append(i)
                sign[m]^=q[a]&q[b]
            elif op==144:sign[m]^=q[a]
            else:sign[m]^=allbits
        val=0;phi=0
        for a,b in zip(q,want):val|=a^b
        for t in sign:phi|=t
        return val,phi
    assert execute(ops,True)==(0,0)
    assert len(phase)==len(targets)==5
    mutations=[('delete phase',p,None)for p in phase]+[('delete data CCX',p,None)for p in targets]
    if k:
        assert len(first)==5
        mutations.extend(('delete gauge CX',p,None)for p in first)
    else:
        # There is no incoming gauge at the root. Corrupt the initially
        # empty word space on one half of the addresses, before computation.
        mutations.extend(('damage empty input',0,(33,i,11+B*i,0,0))for i in range(5))
    mutations.extend(('damage address restoration',len(ops),(33,i,i+1,0,0))for i in range(5))
    assert len(mutations)==20
    results=[]
    for typ,p,added in mutations:
        program=ops.copy()
        if added is None:del program[p]
        else:program.insert(p,added)
        val,phi=execute(program)
        assert val|phi,(k,typ,p)
        if typ=='delete phase':assert phi and not val
        results.append(dict(k=k,mutation=typ,index=p,operation=added if added else ops[p],
            forward=((val|phi)&((1<<n)-1)).bit_count(),reverse=((val|phi)>>n).bit_count(),
            value_or_cleanup=val.bit_count(),phase=phi.bit_count()))
    return results
def main():
    report=[]
    with zipfile.ZipFile('best.zip')as f:
        z=dict(np.load(io.BytesIO(f.read('submission.npz'))))
        B=int(z.get('brot',7));J=B-2
        w=z['angle_words'];arr=np.pad(w,((0,0),(0,(-75)%J))).reshape(len(w),-1,J).transpose(1,0,2)
        left=np.zeros_like(arr[0])
        for k,r in enumerate(arr):
            report.extend(replay(f.read(f'angle_k_{k}.kmb'),k,left,r,B,J))
            left=r
    print(len(report),'rejected out of',20*len(arr),'fixed mutations')
    Path('fixed.json').write_text(json.dumps(dict(rejected=len(report),attempted=20*len(arr),mutations=report),indent=1))
if __name__=='__main__':main()
