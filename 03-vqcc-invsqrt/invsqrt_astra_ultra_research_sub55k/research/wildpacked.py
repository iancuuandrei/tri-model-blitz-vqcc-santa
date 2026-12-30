# SPDX-License-Identifier: Apache-2.0
"""Install the actual 15-code reversible packing at both ends of ROOT."""
from foldkey import *
PART='''def tail_pack(c,X,F):
    # Input on six lines is the normalized low pair and four binary
    # scale positions. The three exceptional x have already been recoded.
    # No extra temporary is used to release the two data lines.
    a,b=X[:2]
    u,v,w,t=F
    start=len(c.ops)
    c.cx(b,u)
    c.cx(t,u);c.ccx(a,u,b);c.cx(t,u)
    c.cx(a,v);c.cx(a,t)
    c.cx(b,t);c.and_erase(v,t,a);c.cx(b,t)
    c.cx(w,t);c.cx(w,b)
    c.and_erase(t,b,w)
    reverse=c.mirror(c.ops[start:])
    def unpack():
        c.reclaim([a,w])
        c.ops.extend(reverse)
    c.unpack_scale=unpack

'''
def run(tag='packed11',parent='key11'):
    z=project(tag,parent)
    f=z/'front.py';s=f.read_text()
    s=s.replace('def front_start(c):',PART+'def front_start(c):')
    s=s.replace('    root.st_root(c, X, 7)','    tail_pack(c,X,F)\n    root.st_root(c, X, 7)')
    s=s.replace('    for j in range(1, 15):','    for j in range(1, 15):\n        if j==2:c.unpack_scale()')
    assert all(t in s for t in (PART,'tail_pack(c,X,F)\n','if j==2:c.unpack_scale()'))
    f.write_text(s,encoding='utf8',newline='\n')
    doc=json.loads((BASE/f'receipts/{parent}_basis.json').read_text())
    doc.update(pack='6 to 4, valid 15 states, consumed by DIV1 j2',parent=parent)
    write(tag+'_basis',doc)
if __name__=='__main__':run(*sys.argv[1:])
