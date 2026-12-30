# SPDX-License-Identifier: Apache-2.0
"""Create c1 and two high correction wires with eight products total."""
from foldkey import *
RES='''# SPDX-License-Identifier: Apache-2.0
"""An affine cofactor shared between the low carry and the two lift signs."""
from core import ONE
from polynomial import graph
from logic import evaluate

@graph
def carry_pair(x0,x1,x2,x3,x4,x5):
    a=(x0^x2)&x3
    b=(x1^x2^x4)&(x1^x2^x3^a)
    z=x4&b
    base=1^x4^b^z^((x3^x4^x5)&(x2^x3^x4^b))
    e=(x2^x3^x4^x5^b)&(x1^x3^x4^a^z)
    return base,1^x2^e

def rebuild(c,inputs,target,high):
    # The six inputs above use U7 as the common offset for x2..x4.
    # On entry five spare wires are available in addition to the target.
    # Retain base on the future high sign. It costs no new product to use it.
    xs=inputs[:5]+[inputs[6]]
    s=inputs[5]
    c.reclaim(high)
    a,b,z=c.alloc(3)
    a0=len(c.ops)
    for i in (2,3,4):c.cx(s,xs[i])
    gates=carry_pair['gates']
    def term(j,tgt):
        g=gates[j]
        evaluate(c,xs,g['left'],g['right'],lambda x,y:c.and_compute(x,y,tgt))
    for j,w in enumerate((a,b,z)):
        term(j,w)
        xs.append(w)
    base=high[1]
    term(3,base)
    c.xor(base,ONE,xs[4],b,z)
    clear=c.mirror(c.ops[a0:])
    xs.append(base)
    prep=len(c.ops)
    term(4,high[0])
    c.xor(high[0],ONE,xs[2])
    unprep=c.mirror(c.ops[prep:])
    c.cx(base,target)
    c.x(s); c.ccx(s,high[0],target); c.x(s)
    c.ops.extend(unprep)
    # h0 depends on both base and the completed c1. The original x2 and
    # x3 are the stored coordinates XOR U7. The same holds for x4.
    V=xs[:6]+[target,base,s]
    evaluate(c,V,[3,5,6,8],[2,5,7,8],lambda x,y:c.and_compute(x,y,high[0]))
    c.xor(high[0],xs[4],s,xs[5],target)
    c.ops.extend(clear)
    c.free_([a,b,z])
    evaluate(c,V,[4],[5,6],lambda x,y:c.and_compute(x,y,high[1]))
    c.xor(high[1],xs[4],xs[5],target)
'''
def patch(z):
    p=z/'residue.py';p.write_text(RES,encoding='utf-8',newline='\n')
    p=z/'folded.py';s=p.read_text()
    s=s.replace('populate();c.z(high[0],p);c.z(high[1],q)','c.z(high[0],p);c.z(high[1],q)')
    s=s.replace('rebuild(c,z+[L[6],T[0]],carry[1])','rebuild(c,z+[L[6],T[0]],carry[1],high)')
    assert '],carry[1],high)' in s
    p.write_text(s,encoding='utf-8',newline='\n')
    for f in ('domain','verify_logic'):
        p=z/(f+'.py');s=p.read_text()
        if f=='domain':
            s=s.replace('z[3]=z[3]^(sig&1)','for j in (2,3,4):z[j]=z[j]^(sig&1)')
            s=s.replace('        reachable[p&524287]=True','''        restore=(c>>1)&1
        for j in (2,3,4):z[j]=z[j]^(sig&1)
        h0=z[4]^c0^restore^((z[3]^c0^restore)&(z[2]^c0^base))
        h1=z[4]^c0^restore^(z[4]&(c0^restore))
        assert np.array_equal(h0,(-c>>2)&1)
        assert np.array_equal(h1,(-c>>3)&1)
        reachable[p&524287]=True''')
            assert 'h0=z' in s
        else:
            s=s.replace('xs[3]=xs[3]^s','for j in (2,3,4):xs[j]=xs[j]^s')
            s=s.replace("    print('Carry exceptions checked separately",'''    for j in (2,3,4):xs[j]=xs[j]^s
    h0=xs[4]^xs[5]^got^((xs[3]^xs[5]^got)&(xs[2]^xs[5]^a))
    h1=xs[4]^xs[5]^got^(xs[4]&(xs[5]^got))
    fit=(h0==(-k>>2&1))&(h1==(-k>>3&1))
    assert np.all(fit[keep&(delta==0)])
    print('Carry exceptions checked separately''')
            assert 'h0=xs' in s
        p.write_text(s,encoding='utf8',newline='\n')
    return {f:sha(z/f)for f in ('residue.py','folded.py','domain.py','verify_logic.py')}
def join(tag='key7',parent='key6'):
    z=project(tag,parent)
    meta=json.loads((BASE/f'receipts/{parent}_basis.json').read_text())
    meta['joint_lift']=patch(z);write(tag+'_basis',meta)
if __name__=='__main__':join(*sys.argv[1:])
