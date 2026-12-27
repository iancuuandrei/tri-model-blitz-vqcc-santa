# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('core.py');s=p.read_text()
s=s[:s.index('def partial_bank')]+s[s.index('def plus'):]
s=s.replace('    start = len(c.ops)\n    if min(L','    from bank import split,partial\n    split_at=split(src,tgt,cin,C)\n    start = len(c.ops)\n    if min(L')
s=s.replace('L == 0 or NW.plan','split_at or L == 0 or NW.plan')
s=s[:s.index('            elif C==2 and cin is None')]+'''            elif split_at:
                partial(c,src,tgt,cin,debts,C,split_at)
'''+s[s.index('            elif NW.plan'):]
p.write_text(s,newline='\n')
p=Path('lift.py');s=p.read_text()
i=s.index('    if carry in (0,1<<b)')
s=s[:i]+'''    if len(c.free)<=3 and len(W)>=7:
        from bank import basis,split
        lo=next(i for i,v in enumerate(word) if v)
        z=basis(T,[carry]+word[lo:])
        if z:
            seq,signals=z
            q,*ss=signals
            if split(ss,W[lo:],q,len(c.free)):
                c.ops.extend(seq)
                plus(c,ss,W[lo:],q)
                c.ops.extend(seq[::-1])
                return
'''+s[i:]
s=s.replace("    assert g==1 and spec['par']==1","    assert g in (0,1) and spec['par']==1")
s=s.replace('    guard,slot,c0=c.alloc(3)\n    W=[guard,slot]+P[:L-1]+[c0]','    discard=c.alloc(g+1)\n    c0=c.alloc()[0]\n    W=discard+P[:L-1]+[c0]').replace('enumerate([guard,slot])','enumerate(discard)')
p.write_text(s,newline='\n')
