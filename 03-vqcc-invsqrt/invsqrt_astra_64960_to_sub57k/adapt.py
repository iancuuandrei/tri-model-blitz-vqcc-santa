from pathlib import Path
p=Path('router.py')
s=p.read_text()
a=s.index('            lane=[select(')
b=s.index("        mark('terminal'",a)
s=s[:a]+'''            # Three independent selector bits realize the four-way
            # multiplexer. The high auxiliary exists only in this interval.
            z=c.and_compute(l,h)
            for g in range(6):
                D=[select(g,p) for p in range(4)]
                if g==1:D[3]=D[1]
                if g==2:D[3]=None
                mux(4*g+r,parts(g,D,z))
            c.and_erase(l,h,z)
            with terminal(r) as J:
                # The last group J is zero whenever p=3. Thus
                # g=8 reduces to an h-controlled J or a previous digit.
                d=[select(g,0,J) for g in range(7)]
                for i in [3,4,5,6]:c.cswap(l,d[i],d[i-1])
                # This ordering leaves the old d[2] at d[6] when l=1.
                mux(24+r,[(None,[d[6]]),(h,[d[6],d[4]])])
                # d[2] actually holds d[3] when l=1. Use the descending
                # permutation instead to retain the upper terminal on d[3].
                mux(28+r,[(l,[d[2]]),(h,[d[5]])])
                mux(32+r,[(h,[d[6]])])
                for i in [6,5,4,3]:c.cswap(l,d[i],d[i-1])
''' +s[b:]
s=s.replace('for i in [3,4,5,6]:c.cswap(l,d[i],d[i-1])','for i in [6,5,4]:c.cswap(l,d[i],d[i-1])').replace('for i in [6,5,4,3]:c.cswap(l,d[i],d[i-1])','for i in [4,5,6]:c.cswap(l,d[i],d[i-1])')
s=s.replace("                # This ordering leaves the old d[2] at d[6] when l=1.\n","").replace("                # d[2] actually holds d[3] when l=1. Use the descending\n                # permutation instead to retain the upper terminal on d[3].\n","").replace('[(l,[d[2]]),(h,[d[5]])]','[(l,[d[3]]),(h,[d[5]])]')
s=s.replace('if j==34 and len(ops)==1:', 'if False and j==34 and len(ops)==1:')
# g=6 controlled h needs d4 and d3 (old) for h=1. l=0 d6=J and l=1 d6=d5.
p.write_text(s)

