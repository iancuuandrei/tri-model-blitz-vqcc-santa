# SPDX-License-Identifier: Apache-2.0
"""Install a phase directly on the last quotient digit before the endpoint."""
from partition import *
def rotate(z,pair=(0,1),cert=None):
    if cert is None:
        key='y0'+''.join('^k'+str(i) for i in pair)
        cert=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks'][key]
    coord=[j for j,s in cert['support']]
    act={j for j,s,w in cert['dual']}
    bd=[(k,s) for k,(j,s) in enumerate(cert['support']) if j not in act]
    assert len(coord)==34 and len(set(coord))==34
    f=z/'angles.py'
    s=f.read_text()
    i=s.index('# Rows defining');j=s.index('def solve(',i)
    replace(f,s[i:j],'''# Coordinates of the exact minimax face for the streamed digit.
# No rotation coefficients are serialized. BOUNDARY pins active zero
# dual-weight rows to choose a vertex of the optimal face.
WITNESS='''+repr(tuple(coord))+'\nBOUNDARY='+repr(bd)+'\n\n')
    f=z/'router.py'
    replace(f,'    return w^((k>>1)&1)','''    # Position zero is tapped directly at the final MAIN decision.
    kc=np.minimum(k,7)
    a=(y&1)'''+''.join('^((kc>>'+str(i)+')&1)' for i in pair)+'''
    return (w&~1)|a''')
    replace(f,'        ang=coeff[\'angles\'][j]'.replace("\\\\",""),'        if j==0:return  # already emitted in mainstage\n        ang=coeff[\'angles\'][j]'.replace("\\\\",""))
    f=z/'bm.py'
    replace(f,'def mainstage(c, U, v):','def mainstage(c, U, v, F, coeff):')
    replace(f,'    c.extra = []\n','''    # The low quotient sign is live, complemented, in reg[2]. This
    # phase is computed before digit extraction and has no adjoint copy.
    start=len(c.ops)
    a=reg[2]
    taps=[F[i] for i in '''+repr(pair)+''']
    c.xor(a,ONE,*taps)
    c.zp(a,coeff['angles'][0])
    c.xor(a,ONE,*taps)
    c.install(start,lambda:None)
    c.extra = []
''')
    replace(z/'build.py','mainstage(c, U, v)','mainstage(c, U, v, F, coeff)')
def combined(name,with_phase=True,delay=True):
    z=fresh(name)
    if delay:bridge(z)
    if with_phase:rotate(z)
    patch(z)
    return z
if __name__=='__main__':combined(sys.argv[1])
