"""Recreate just the NORM drop-in from the selected 17+17 routes and GF(2) certificates."""
from env_local import *
from finalgen import make, gen
import re, ast, textwrap

def winner():
    s=make()
    s=s.replace('    save_ops = c.ops\n','''    save_ops = c.ops
    # Match the incoming generator's free-wire order at the block exit.
    pool = c.free.copy()
''').replace('    c.reclaim(F)\n','''    c.reclaim(F)
    # The reference inverse returns the six top stack slots in this order.
    # Preserve it so the forward stages after NORM see the same allocation.
    expected = pool[:-6] + [pool[j] for j in (-1, -6, -5, -2, -3, -4)]
    assert sorted(expected) == sorted(c.free)
    c.free[:] = expected
''')
    s=s.replace('    # Un-inject SMALL_N to x << 18 (so x=1,2,3 shift down by k=9 in NET11 and X[20]=X[21]=0!).','    # For inputs 1..3 the inverse starts with x << 18 and uses shift class 9.')
    s=s.replace('    # The seven nonconstant scale monomials of degree <=2 that we use.', '''    # Besides the four binary bits, only three pairwise products are needed.
    # P7 = f3 XOR f0*f1*f2 for classes 0..9, even after the small recode.''')
    s=s.replace('    # U indices for a parity control and records to receive the change.', '''    # U indices for a parity control and records to receive the change.
    # A before/after CNOT pair saves the XOR difference of either endpoint.
    # "hm" is a single parity accumulated from both lanes.''')
    s=s.replace('    # Each expression is the sign bit of the indicated measured value,','''    # Each expression is the sign bit of the indicated measured value,''')
    s=s.replace('    # as a polynomial of degree at most two on reachable states.', '''    # as a polynomial of degree at most two on reachable states. Numeric
    # labels are Q wires, x labels are physical data positions at this cut.
    # The first two repairs refer to a partially unshifted word. In a8, hm
    # has yet to receive the odd switch at index 6.''')
    s=s.replace("    aux['a2'] = c.alloc()[0]", """    # The remaining even switch acts only on classes 0,1,2. P1 XOR P2
    # is the required control there. Higher classes have 0 at both ends.
    aux['a2'] = c.alloc()[0]""")
    s=s.replace('    # After adding P2 to the two remaining records their product is P3.', '''    # At class 2, a2 and b2 are the leading bits. Their OR is one.
    # Above class 2 they vanish. Below it their product is zero.
    # Thus (a2 XOR P2) * (b2 XOR P2) = P3, without storing P3.
    # Only the P6 and P4 sign corrections may need the actual wire.
    # Their independent outcomes use it with probability 3/4.''')
    s=s.replace('    m5 = c.hmr', '''    # Q5 = P5 XOR P3. The second term costs a CZ on the two records.
    m5 = c.hmr''')
    s=s.replace('    c.bit_store0(m4,m6)', '    # If m6 was set, the P4 correction is already complete.\n    c.bit_store0(m4,m6)')
    s=s.replace("    for u,v in "+repr(json.load(open('compressed_spec.json'))['change'])+":",'''    transform = (
        (6, 4), (6, 3), (6, 1), (6, 0), (5, 6), (5, 2), (6, 5),
        (4, 6), (4, 2), (4, 0), (6, 4), (3, 6), (3, 5), (3, 0),
        (2, 6), (2, 4), (2, 0), (1, 6), (6, 1), (0, 6), (6, 0),
    )
    for u, v in transform:''')
    a=s.index('    routes = (')
    pre,body=s[:a],s[a:]
    body=re.sub(r',(?=[a-zA-Z0-9\'(])',', ',body)
    body=body.replace('{k:c.alloc()', '{k: c.alloc()').replace('2*a+lane','2 * a + lane').replace('2*b+lane','2 * b + lane')
    out=[]
    for line in body.splitlines():
        if line.startswith("        '") and len(line)>98:
            k,v=line.strip().split(': ',1)
            parts=textwrap.wrap(ast.literal_eval(v[:-1]),width=76)
            out.append('        '+k+': (')
            for i,z in enumerate(parts):out.append('            '+repr(z+(' 'if i<len(parts)-1 else '')))
            out.append('        ),')
        else:out.append(line)
    s=pre+'\n'.join(out)+'\n'
    assert "P3. If all four" not in s
    return s
if __name__=='__main__':gen(sys.argv[1] if len(sys.argv)>1 else 'norm9475',winner())
