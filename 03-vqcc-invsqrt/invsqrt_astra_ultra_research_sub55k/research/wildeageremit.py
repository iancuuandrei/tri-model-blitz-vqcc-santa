# SPDX-License-Identifier: Apache-2.0
"""Full EAGER circuit at the current y/v interface. The low divisor bit is
retired after the high-class decoder. It stays free until the reverse of
fractional step four has completed. Reclaim it by one table and a signed gap."""
from foldkey import *
FRAGMENT='''
def reconstruct(c,v,reg):
    # The high quotient bits in this slice are in the negative frame. The two
    # low coordinates are still actual remainder digits. The sign of a
    # modular 18-bit difference distinguishes the adjacent odd/even bins.
    old=c.cap,c.free[:],c.live
    c.cap=68
    c.free=list(range(c.cap-1,35,-1))+c.free
    c.live=c.cap-len(c.free)
    assert len(c.free)==35
    b=c.alloc(18)
    n=len(c.ops)
    lookup(c,v[1:],b,[(-w)&((1<<18)-1) for w in THRESHOLDS])
    clean=c.rev(c.ops[n:])
    src=reg[4:22]
    c.flip(src[2:])
    edges=[];last=None
    for j in range(17):
        r,k=A._maj_compute(c,b[j],src[j],last)
        edges.append((b[j],src[j],last,r,k));last=r
    c.xor(v[0],src[17],b[17],last)
    for u in reversed(edges):A._maj_erase(c,*u)
    c.flip(src[2:])
    c.ops.extend(clean)
    c.free_(b)
    assert len(c.free)==35
    c.cap,c.free,c.live=old

def retirement(c,v,reg):
    c.eager_debt=c.bit()
    def repair():
        reconstruct(c,v,reg)
        c.z(v[0],c.eager_debt)
    c.install(len(c.ops),repair,c.free+c.extra)
    c.extra.append(v[0])
'''
def create(tag='eager11',parent='key11'):
    doc=json.loads((BASE/'receipts/wildslice.json').read_text())
    h=doc['cases']['3']['trials'][4];assert h['collision_intervals']==0 and h['bits']==18
    z=project(tag,parent)
    raw=(BASE/'research/wildanf.py').read_text();p=raw[raw.index('def anf'):raw.index('def signed_product')]
    extra='# SPDX-License-Identifier: Apache-2.0\nfrom core import A\nTHRESHOLDS = '+repr(h['bounds'])+'\n\n'+p+FRAGMENT
    (z/'reconstitute.py').write_text(extra,encoding='utf8',newline='\n')
    def mod(name,pattern,replace):
        f=z/name;raw=f.read_text();assert pattern in raw
        f.write_text(raw.replace(pattern,replace),encoding='utf8',newline='\n')
    mod('bm.py','        s = reg[10 - j]','        if j==4:\n            from reconstitute import retirement\n            retirement(c,v,reg)\n        s = reg[10 - j]')
    mod('build.py','    finish()\n    stages','    c.ops.append(("HMR",v[0],c.eager_debt))\n    finish()\n    stages')
    mod('build.py','K.Sim(len(x), 36)','K.Sim(len(x), 68)')
    mod('clifford.py','36','68')
    mod('affine_erase.py','36','68')
    mod('affine_erase.py','range(37)','range(69)')
    write(tag+'_basis',dict(parent=parent,width=68,classification=h,stage='after END, before inverse step 3'))
if __name__=='__main__':create()
