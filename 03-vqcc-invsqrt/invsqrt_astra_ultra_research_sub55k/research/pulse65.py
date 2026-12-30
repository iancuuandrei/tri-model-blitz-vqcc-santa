# SPDX-License-Identifier: Apache-2.0
"""Retire q18 inside the w23 decoder, reusing the measured line."""
from foldkey import *
PART='''    # Two independent feature products are collected before the q18
    # measurement. Its freed line takes the two output products directly.
    # On the six input wires ordered q21,q20,q19,q18,q17,w22,
    # A=(q21+q20+q19) q18 + q18 and B=(q21+q19+q18)(q19+q17+w22).
    from sparse import term
    other=c.alloc()[0]
    x=M[:5]+[word[-1]]
    term(c,x,[0,1,2],[3],z)
    c.cx(x[3],z)
    term(c,x,[0,2,3],[2,4,5],other)
    marks=[c.hmr(x[3])]
    short=x[:3]+x[4:]+[z,other]
    c.xor(x[3],short[4],short[5])
    term(c,short,[0,2,3,4,5],[1,2,3,4,6],x[3])
    term(c,short,[2,4,5],[3,4],x[3])
    ma=c.hmr(z)
    mb=c.hmr(other)
    # First part of B excludes q18. Its remaining terms are repaid
    # as the needed inverse digits reappear.
    c.z(x[2],mb)
    for r,s in ((2,4),(0,4),(0,2),(5,2),(5,0)):c.cz(x[r],x[s],mb)
    c.swap(z,x[3])
    c.free_([other])
    w=c.alloc()[0]
    from formulae import w24b
    c.free_([v[3]])
'''
REST='''            c.z(q, marks[j])
            if j==0:
                c.cz(v[3],v[2],mb)
                c.cz(v[3],word[21],mb)
            if j==1:
                c.cz(v[3],v[4],mb)
                # The last inverse digit uses'''
def patch(z):
    p=z/'endpoint.py';u=p.read_text()
    u=gap(u,'    small(c,M[:5]+','    via(c, M[:3]',PART)
    u=u.replace('''            c.z(q, marks[j])
            if j==1:
                # The last inverse digit uses''',REST)
    u=u.replace('''        for a, b in [(w, 15), (z, 14)]:''','''        # A is quadratic once the original q bits have returned.
        c.z(v[3],ma)
        for t in (4,5,6):c.cz(v[t],v[3],ma)
        for a, b in [(w, 15), (z, 14)]:''')
    assert REST in u and 'ma=c.hmr' in u
    p.write_text(u,encoding='utf8',newline='\n')
    return sha(p)
def make(tag='key5',parent='key4'):
    z=project(tag,parent)
    meta=json.loads((BASE/f'receipts/{parent}_basis.json').read_text())
    meta['retire_q18']=patch(z);write(tag+'_basis',meta)
if __name__=='__main__':make(*sys.argv[1:])
