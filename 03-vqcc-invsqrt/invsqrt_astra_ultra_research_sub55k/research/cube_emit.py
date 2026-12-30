# SPDX-License-Identifier: Apache-2.0
"""Replace the nonlinear terminal cubic parity by the high XOR low comparison.
The upper cubic products and the rounded exponent protocol are unchanged."""
from bus_emit import *
from cube_base import make as cube_words
def simpler(z):
    f=z/'hsearch.py'
    replace(f,'clock=4, shift=-4, phase=0):','clock=4, shift=-4, phase=0, linear_low=False):')
    replace(f,'    h = w + cub + shift','''    if linear_low:
        assert (bits,depth,clock,shift,phase)==(8,13,4,-3,0)
        # Magnitude bins 000 to 111. Keep the two high bits of the
        # nearest integer cube, choosing g=A XOR B for its lowest bit.
        mag=(t^(t>>15))>>8
        g=((mag>>2)^(mag>>1))&1
        cub=((np.abs(cub)&-2)|g)*(1-2*(t<0).astype(np.int64))
    h = w + cub + shift''')
    f=z/'folded.py'
    replace(f,'def correction():\n    return spec(8,13,4,-3,0)','''def correction():
    return spec(8,13,4,-3,0,linear_low=True)

@lru_cache(None)
def original_scale_profile():
    # Keep the pre-DIV2 exceptional address map derived by the parent.
    return spec(8,13,4,-3,0)''')
    s=f.read_text();i=s.index('    def compute_g(');j=s.index('    def fold_maj_a(',i)
    replace(f,s[i:j],'')
    replace(f,'    def compute_c4(g_w,out=None,erase=False):','''    def compute_c4(out=None,erase=False):
        # The folded sign in A and B cancels. Build the first operand
        # before temporarily changing Z[2] for the second operand.
        g_w=Z[2]''')
    replace(f,'        c.cx(Z[1],g_w);c.x(g_w)','        c.xor(g_w,Z[3],Z[1],ONE)')
    replace(f,'        c.x(g_w);c.cx(Z[1],g_w)','        c.xor(g_w,ONE,Z[1],Z[3])')
    replace(f,'''    g_w=compute_g()
    c4_w=compute_c4(g_w)
    run_row(4,c4_w)
    compute_c4(g_w,c4_w,erase=True)
    compute_g(erase=True,g_wire=g_w)''','''    c4_w=compute_c4()
    run_row(4,c4_w)
    compute_c4(c4_w,erase=True)''')
    replace(f,'Putting c4 (needs g_w + c4_w) on row 4 gives row 3 five free wires (-1.50 T net).','Using the affine cubic bit on row 4 releases one more inverse carry position.')
    replace(z/'exception.py','from folded import correction','from folded import original_scale_profile as correction')
    replace(z/'verify_logic.py','[253056,253057,253184]','[253056,253057,253184,253312]')
    replace(z/'domain.py','[253056,253057,253184]','[253056,253057,253184,253312]',2)
def projectcube(name,base='cube6_winner'):
    info=json.loads((BASE/'receipts'/(base+'.json')).read_text())['winner']
    z=combined(name,False)
    rotate(z,cert=info['fit'])
    switch(z);static_patch(z)
    simpler(z)
    report=install_bus(z,info,cube_words(6))
    report['magnitude_low']='A XOR B'
    write(name+'_basis',report)
    return z
if __name__=='__main__':projectcube(*sys.argv[1:])
