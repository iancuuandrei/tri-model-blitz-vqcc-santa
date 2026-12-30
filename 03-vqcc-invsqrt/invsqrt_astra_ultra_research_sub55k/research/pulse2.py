# SPDX-License-Identifier: Apache-2.0
"""Combine the two early-release digit networks."""
from foldkey import *
PART='''            elif j==1:
                # Translate w22 directly into q19 and swap it out. Initially
                # xs=(q18,w21,w22,w23,w24,w25). With J=w22 the two features
                # are A=J+w24(w23+w25), B=J+(q18+w21+J+w23+w24)(J+w23+w25).
                t=c.alloc()[0]
                term(c,xs,[4],[3,5],q)
                term(c,xs,[0,1,2,3,4],[2,3,5],t)
                J=xs[2]
                c.cx(J,q); c.cx(J,t)
                front=xs[:2]+xs[3:]+[q,t]
                c.xor(J,front[0],front[1],front[3],front[6])
                term(c,front,[0,3,6],[1,3,6],J)
                term(c,front,[2,6],[5],J)
                c.cx(q,t)
                c.ops.append(('HMR',t,c.join_sign))
                c.free_([t])
                # B+A. Before retiring A there are three extra CZ terms.
                m=c.join_sign
                for other in (J,xs[4],xs[5]):c.cz(q,other,m)
                c.ops.append(('HMR',q,c.top_measure))
                c.swap(J,q)
                c.free_([J])
                # All remaining terms are on the new coordinates. w22
                # reappears when the inverse division reaches the leading row.
                c.z(xs[3],m)
                for r,s in ((3,0),(3,1),(5,0),(5,1),(5,3)):c.cz(xs[r],xs[s],m)
                c.cz(xs[4],q,m)
                c.cz(xs[4],xs[3],c.top_measure)
                c.cz(xs[5],xs[4],c.top_measure)
'''
def patch(z):
    p=z/'endpoint.py';u=p.read_text()
    u=gap(u,'            elif j==1:small','            else:via',PART)
    u=gap(u,'                # The last inverse digit uses','        c.x(M[0])','''            if j==2:
                c.cz(q,word[23],c.join_sign)
''')
    u=u.replace('    from sparse import small\n','')
    p.write_text(u,encoding='utf8',newline='\n')
    p=z/'bm.py';u=p.read_text()
    u=gap(u,'            top_measure = c.bit()','            c.install(pos, rev)','''            top_measure = c.bit()
            c.join_sign=c.bit()
            def rev():
                restore()
                # Restored wires z and reg[22] are ~w22 and ~w21.
                # A needs w22. A+B needs w22(1+q18+q19+w21).
                c.x(z)
                c.z(z,top_measure)
                for a in (v[3],v[4],reg[22]):c.cz(z,a,c.join_sign)
                c.x(z)

''')
    p.write_text(u,encoding='utf8',newline='\n')
    return [sha(p),sha(z/'endpoint.py')]
def make(tag='key6',parent='key5'):
    z=project(tag,parent)
    meta=json.loads((BASE/f'receipts/{parent}_basis.json').read_text())
    meta['retire_w22']=patch(z);write(tag+'_basis',meta)
if __name__=='__main__':make(*sys.argv[1:])
