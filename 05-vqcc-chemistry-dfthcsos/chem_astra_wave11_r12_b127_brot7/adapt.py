# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
C=Path('compiler')
def orig(name):return (Path("prior42a")/(name+'.py')).read_text()
def save(name,s):
    (C/(name+'.py')).write_text(s.replace('# SPDX-License-Identifier: Apache-2.0','# SPDX-License-Identifier: Apache-2.0\n# Wave 11. Generalize #42 to variable word count, bit width, and high domain.'),newline='\n')
def cut(s,a,b,new):return s[:s.index(a)]+new+s[s.index(b):]
save('rank',orig('rank').replace('deltas(z)','deltas(z,J=6)').replace('0,3))).reshape(-1,13,6)','0,(-75)%J))).reshape(len(z),-1,J)'))
save('kmb',orig('kmb').replace('def registers(ns,b):','def registers(ns,b,J):').replace('range(6)}}','range(J)}}').replace('encode(lines,ns,b)','encode(lines,ns,b,J)').replace('registers(ns,b)','registers(ns,b,J)').replace("bits,format='kmb'","bits,J,format='kmb'").replace('registers(ns,bits)','registers(ns,bits,J)').replace('ns+6*b','ns+J*b').replace('nreg==7','nreg==J+1'))
save('prove',orig('prove').replace('    for k,d in enumerate(deltas(f[\'angle_words\'])):',"""    J=prior['J']
    assert J in (5,6)
    for k,d in enumerate(deltas(f['angle_words'],J)):""").replace("b,format='kmb'","b,J,format='kmb'").replace('j in range(6)','j in range(J)').replace('6*b','J*b').replace("==13 and stats['negative_rejections']==260","==(75+J-1)//J and stats['negative_rejections']==20*len(entries)").replace('stats=dict(loaders=entries','stats=dict(J=J,loaders=entries'))
s=orig('compile').split('def one(')[0]
save('compile',s.replace('6-word','5- and 6-word').replace('ns,b,low,H):','ns,b,low,H,J):\n        self.J=J').replace('kmb.encode(self.lines,self.ns,self.b)','kmb.encode(self.lines,self.ns,self.b,self.J)'))
s=orig('dictionary')
s=s.replace('80-len(rows)','128-len(rows)').replace('assert len(rows)<=80','assert len(rows)<=128').replace('groups=5 if len(rows)<=64 else 6','groups=8 if len(rows)>93 else 7')
s=s.replace('    for k in range(0,r,groups):\n        n=min(r-k,groups)','    k=0\n    while k<r:\n        n=min(r-k,groups)')
s=s.replace('    check(rows,out,15)\n    return out\ndef plan','        k+=n\n    check(rows,out,15)\n    return out\ndef plan')
s=s.replace('if r<24 or len(K)<35:', 'if r<24 or len(K)<35:\n        if r>=4:return balanced(rows,7,r,seed)')
s=s.replace('def fallback(rows,n,r):','''def balanced(rows,n,r,seed):
    # For nearly full row rank, two disjoint bases on each even
    # output block and a third on the remaining odd coordinate.
    rng=Random(seed)
    options=[]
    if n*r%2 or r<4:return fallback(rows,n,r)
    for attempt in range(60):
        keep=[];P={}
        for _ in range(2000):
            s=rng.randint(1,(1<<r)-1);m=scatter(s,n)
            a=rng.randint(1,(1<<n)-1);b=rng.randint(1,(1<<n)-1)
            D=P.copy()
            if add(D,a*m,1<<len(P)) is not None or add(D,b*m,2<<len(P)) is not None:continue
            P=D;keep.append((a,b,s))
            if len(P)==n*r:break
        if len(P)==n*r:
            h=[0]*(n*r)
            for i,x in enumerate(rows):
                for j in bits(solve(P,x)):h[j]|=1<<i
            out=[(a,b,h[2*i],h[2*i+1],s)for i,(a,b,s) in enumerate(keep)]
            check(rows,out,n)
            return out
    return fallback(rows,n,r)
def fallback(rows,n,r):''')
save('dictionary',s)
s=orig('wave').split('def solve_one')[0]
s=s.replace('pattern():','pattern(H):').replace('range(155)','range(H)').replace('pattern() if twist','pattern(H) if twist').replace('twist=0):','twist=0,J=5):').replace('first=ns+6*b','first=ns+J*b')
s=cut(s,'    if size<10:', '    while True:', '''    assert 2<low<=4 and H<=192 and H<=2*cap+10
    # Split the high address into two small label algebras. Keep both
    # quadratic shear generators available before any wire is reused.
    for offset in (0,4):
        for j in range(1,1<<min(4,ns-low-offset)):
            if j.bit_count()<2:continue
            u=j&-j;v=j^u
            x,y=[sum(((i>>offset)&m==m)<<i for i in range(H)) for m in (u,v)]
            if solve(lookup(q),x&y) is None:create(x,y)
    cache=len(q)-len(free)
    if twist:rebase()
    while len(q)<size:
        x,y=(mul(rng.getrandbits(len(q))&~1,list(q.values()))for _ in range(2))
        if solve(lookup(q),x&y) is None:create(x,y)
''')
s=s.replace('size-len(free)-cache','max(0,size-len(free)-cache)').replace('max(probes)','max(probes,default=0)')
save('wave',s)

