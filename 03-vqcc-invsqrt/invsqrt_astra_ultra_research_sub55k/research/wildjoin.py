# SPDX-License-Identifier: Apache-2.0
"""Change of basis for the quotient, the collector and the endpoint phases."""
from foldkey import *
TRANSFER='''        # Move the phase charges to the two sides of the same involution.
        # The difference of the pivot is w22, with the old sign on wire 22
        # unchanged throughout. The retired sign slot is now the third AND.
        c.free_([z])
        tap(c,'post13',reg,v,F)
        transfer=23 in TAPS.get('post14',())
        if transfer:c.x(reg[0])
        pivot=reg[13]
        def frame_side():
            for w in reg[14:22]:c.cx(pivot,w)
            c.z(pivot,top)
            for a in (v[3],v[4],reg[22]):c.cz(pivot,a,c.join_sign)
            if transfer:c.cx(pivot,reg[0])
        frame_side()
        c.x(reg[22])
        via(c,v[::-1][:6]+[reg[22]],pivot,program('w22'),reg[:3],initial_zero=False)
        c.x(reg[22])
        frame_side()
'''
def patch(f):
    code=gap(f.read_text(),'        from sparse import restore_top','        assert len(c.free)==3',TRANSFER)
    code=code.replace('charges=[marker]+[m for j,m','charges=[m for j,m')
    code=code.replace('The discarded column is recreated only at the interface where it is used.','The final frame doubles as the repair for two endpoint measurements.')
    f.write_text(code,encoding='utf8',newline='\n')
def make(tag='key11',parent='key10'):
    meta=json.loads((BASE/f'receipts/{parent}_basis.json').read_text())
    z=project(tag,parent)
    patch(z/'reduced.py')
    meta.update(phase_handoff='w22 on the pivot of the short inverse',parent=parent)
    write(tag+'_basis',meta)
if __name__=='__main__':make(*sys.argv[1:])
