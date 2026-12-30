from env_local import *
import difflib
def initial():
    src=HERE/'clean/vendor/norm_root.py'
    s=src.read_text()
    s=s.replace('    # Un-shift BOTH', '''    # At switch (8,10) the two changes are precisely the leading pair
    # for k in {1,2}, and both zero otherwise. The pair is nonzero
    # throughout those classes, so it pays the P3 sign later.
    pair12 = c.alloc(2)
    # Un-shift BOTH''').replace('''        sel_u(terms)
        c.cswap(s_u, X[2 * a], X[2 * b])
        c.cswap(s_u, X[2 * a + 1], X[2 * b + 1])
        sel_u(terms)''','''        sel_u(terms)
        if (a,b) == (8,10):
            for i,z in enumerate(pair12): c.cx(X[20+i],z)
        c.cswap(s_u, X[2 * a], X[2 * b])
        c.cswap(s_u, X[2 * a + 1], X[2 * b + 1])
        if (a,b) == (8,10):
            for i,z in enumerate(pair12): c.cx(X[20+i],z)
        sel_u(terms)''')
    return s.replace('''        c.cand_compute(a, b, u_tmp, m)''','''        if j == 3:
            # P3 = P1 XOR OR(pair12). X[16:20] are currently inverted.
            l,h=pair12
            c.z(P_u[1],m); c.z(l,m); c.z(h,m); c.cz(l,h,m)
            for i,z in enumerate(pair12):
                # z = P1 x_{18+i} XOR P2 x_{16+i} in the original frame.
                t=c.hmr(z)
                for r,bit in ((1,18+i),(2,16+i)):
                    c.z(P_u[r],t)
                    c.cz(P_u[r],X[bit],t)
            c.free_(pair12)
            continue
        c.cand_compute(a, b, u_tmp, m)''')
def gen(name,s):
    root=extract(name)
    path=root/'vendor/norm_root.py'
    old=path.read_text()
    path.write_text(s,newline='\n')
    patch=difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/vendor/norm_root.py',tofile='b/vendor/norm_root.py')
    (HERE/(name+'.patch')).write_text(''.join(patch),newline='\n')
    print(name,digest(path))
if __name__=='__main__':gen('pair3',initial())
