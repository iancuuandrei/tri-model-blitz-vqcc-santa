# SPDX-License-Identifier: Apache-2.0
"""Stitch three actual reversible programs. Only the arithmetic inputs
are passed to the middle. Logical wire renaming does not require swaps."""
from env35 import *
import re
M6=W/'m6_0'
TOK=re.compile(r'\b([qb])(\d+)\b')
def remap(lines,wire,base):
    def edit(m):
        tag,i=m.groups()
        return tag+str(wire[int(i)] if tag=='q' else base+int(i))
    assert sorted(wire)==list(range(35))
    return [TOK.sub(edit,l)for l in lines]
def width(lines):return max([-1]+[int(i) for l in lines for i in re.findall(r'\bb(\d+)\b',l)])+1
def raw(c,inputs):
    return K.kmx_text(c,inputs).splitlines()
def alt_front(fn):
    c,p,v,k=fn()
    f=raw(c,list(range(22)));split=len(f)
    c.ops.extend(c.rev(c.ops))
    lines=raw(c,list(range(22)))
    assert lines[:split]==f
    return lines,dict(split_op=split-23,P=p,v=v,k=k,free=c.free)
def std_front():
    return (M6/'u5_front.kmx').read_text().splitlines(),read(M6/'u5_front.json')
def std_back():return (M6/'back_without_t.kmx').read_text().splitlines()[31:]
def alt_back(fn):
    b=fn()
    return raw(b,list(range(21))+list(range(23,32)))[31:]
def join(front,mid,back):
    f,doc=front
    c,U=mid[:2]
    reg=list(range(29));p=doc['P'];v=doc['v'];k=doc['k']
    ml=p+v+k+doc['free']
    h=len(raw(c,reg))-30
    c.ops.extend(c.rev(c.ops))
    body=raw(c,reg)[30:]
    spare=[ml[x]for x in c.free]
    assert len(spare)==5
    bmap=[ml[x]for x in U]+spare[:2]+v+k+spare[2:]
    b1=width(f);b2=b1+width(body)
    midlines=remap(body,ml,b1)
    backlines=remap(back,bmap,b2)
    cut=doc['split_op']+23
    out=f[:cut]+midlines[:h]+backlines+midlines[h:]+f[cut:]
    return out,dict(front_ops=cut-23,conversion_ops=h,back_ops=len(back),P=p,U=bmap[:21],v=v,k=k,spare=spare)
def build(name,mid,front=None,back=None,phase=240.81203984901856):
    folder=ROOT/name
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/'invsqrt.kmb').exists(),'use a new candidate id'
    f=front or std_front()
    b=back or std_back()
    arithmetic=price(mid[0])
    out,cut=join(f,mid,b)
    txt='\n'.join(out)+'\n'
    kmx=folder/'invsqrt.kmx';kmb=folder/'invsqrt.kmb'
    kmx.write_bytes(txt.encode('ascii'));kmb.write_bytes(encode(txt))
    audit=count(kmx)
    nq=1+max(int(i)for i in re.findall(r'\bq(\d+)\b',txt))
    assert nq==35 and len(audit['arbitrary_wires'])<=4
    result=dict(name=name,qubits=nq,compiled=True,ops=len(out)-23,sha256=sha(kmb),kmx=sha(kmx),
        conversion=arithmetic,cut=cut,audit=audit,phase=phase,expected=(audit['expected']+phase)*nq)
    print(name,len(out)-23,audit['expected'],result['expected'],result['sha256'],flush=True)
    save(folder/'ledger.json',result)
    return result
if __name__=='__main__':
    import bridge
    build('reference',bridge.build())

