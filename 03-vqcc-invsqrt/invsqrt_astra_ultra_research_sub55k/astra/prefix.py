# SPDX-License-Identifier: Apache-2.0
"""Unitary first signed multiplicative digit at Q35 on normalized input.
The two low tags are deliberately retained and are uncomputed by the reverse.
The central carry cells use 2 or 4 products per input bit plus free linear maps."""
from gates import x as flip, cx, ccx, HEADER
from cellsearch import *
from bkm import schedule
from collections import Counter
def lin(a,b,wires):
    """Emit the invertible linear change of coordinates from a to b."""
    lookup={v:i for i,v in enumerate(combos(a))}
    mat=[lookup[t] for t in b]
    steps=[]
    def add(i,j):
        mat[j]^=mat[i]
        steps.append(cx(wires[i],wires[j]))
    for j in range(len(mat)):
        if not mat[j]>>j&1:
            i=next(i for i in range(j+1,len(mat)) if mat[i]>>j&1)
            add(i,j)
        for i in range(len(mat)):
            if i!=j and mat[i]>>j&1:add(j,i)
    assert mat==[1<<i for i in range(len(a))]
    return steps[::-1]
def cell(ks,path,wires):
    a,b=boundary(ks)
    if len(ks)==1:a,b=a[:-1],b[:-1]
    out=[]
    for one,two,target,stable in path:
        focus=[one,two,target]
        for q in stable:
            if len(canonical(focus+[q]))>len(focus):focus.append(q)
        assert len(focus)==len(a)==len(wires)
        out.extend(lin(a,focus,wires))
        out.append(ccx(*wires[:3]))
        focus[2]^=one&two
        a=focus
    return out+lin(a,b,wires)
def compare(t,z,spares):
    """Compute N<=t by a carry chain of 4-bit checkpoints."""
    first=0
    while t>>first&1:first+=1
    seq=list(range(first,22))
    blocks=[seq[i:i+4] for i in range(0,len(seq),4)]
    history=[]
    prev=None
    for j,block in enumerate(blocks):
        dst=z if j+1==len(blocks) else spares[3+j]
        last=prev
        f=[]
        for i,q in enumerate(block):
            use=dst if i+1==len(block) else spares[i]
            if last is None:step=[cx(q,use),flip(use)]
            elif t>>q&1:step=[flip(last),ccx(q,last,use),flip(last),flip(use)]
            else:step=[flip(q),ccx(q,last,use),flip(q)]
            if use!=dst:f.extend(step)
            last=use
        hist=f+step+f[::-1]
        if dst==z:return history+hist+history[::-1]
        history.extend(hist)
        prev=dst
def program():
    cells=json.loads(pathlib.Path('cells.json').read_text())
    js,cuts=schedule(26,27,(7,22))
    z=30
    steps=[('compare',compare(int(cuts[0])//36,z,list(range(22,30))))]
    for j,(width,ks) in enumerate([(22,(3,)),(24,(3,)),(26,(3,5)),(27,(3,5))]):
        carry=list(range(width,width+max(ks).bit_length()))
        ops=[flip(carry[1])] if j==3 else []
        for i in range(width):
            ops.extend(cell(ks,cells[str(ks)],[i]+carry+([z] if len(ks)>1 else [])))
        steps.append(('multiply '+str(j),ops))
    return steps
def main():
    km=kickmix()
    steps=program()
    ops=sum((s for _,s in steps),[])
    # Physical words q0..29: 2 retained rounding tags, 27 bits of T1, zero.
    # q30: direction. q31..34: k unchanged.
    text=HEADER+'X q34\nX q34\n'+'\n'.join(ops)+'\n'
    ckt=km.Circuit(text)
    undo=km.Circuit('\n'.join(ops[::-1])+'\n')
    assert ckt.num_qubits==35
    cost={k:sum(op.startswith('CCX') for op in s) for k,s in steps}
    assert int(ckt.operation_statistics().num_toffoli_like)==sum(cost.values())
    js,cuts=schedule(26,27,(7,22))
    reg=km.array([km.q(i) for i in range(35)])
    sh=np.arange(35,dtype=U)[:,None]
    count=0
    s=km.Simulator(batch_size=8192,seed=134,counting_operations=True,debug_print=False)
    for xs in chunks(8192):
        k,v=scale(xs)
        size=len(xs)
        if size!=8192:s=km.Simulator(batch_size=size,seed=134,counting_operations=True,debug_print=False)
        start=(v|(k<<31)).astype(U)
        b=(v*36<=cuts[0]).astype(I)
        r=v*(81+144*b)+2
        expected=(r|(b<<30)|(k<<31)).astype(U)
        assert r.max()<1<<29
        inp=((start[None,:]>>sh)&1)!=0
        s.clear_for_shot();s.write_across_shots(reg,inp);s.do(ckt)
        assert np.array_equal(s.read_across_shots(reg),((expected[None,:]>>sh)&1)!=0)
        s.do(undo)
        assert np.array_equal(s.read_across_shots(reg),inp)
        count+=size
    d=dict(method='native Kickmix Q35 isolated first step, normalized input and scale',count=count,
        errors=0,dirty_or_restoration=0,forward=sum(cost.values()),round_trip=2*sum(cost.values()),Q=35,
        ops=len(ckt),tags=2,breakdown=cost,cut=int(cuts[0])//36,kmx_sha256=hashlib.sha256(text.encode()).hexdigest(),
        module=km.__file__,module_sha256=digest(km.__file__))
    print(d)
    save('prefix',d,['gates.py','cellsearch.py','cells.json','prefix.py','common.py','bkm.py'])
if __name__=='__main__':main()
