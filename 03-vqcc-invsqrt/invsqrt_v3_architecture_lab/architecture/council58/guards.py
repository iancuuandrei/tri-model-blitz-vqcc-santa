# SPDX-License-Identifier: Apache-2.0
"""Search across conditional arithmetic repairs, which are outside the
unconditional affine eliminator. The search generates falsifiable candidates
on legal samples. Recheck each rewritten circuit independently."""
from pathlib import Path
import numpy as np,sys,json,random,itertools
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'engine'))
from affine_erase import sample,packed
from prefix import solve

def run(path,tries=18):
    lines=Path(path).read_text().splitlines()
    X=sample()
    one=packed(np.ones(len(X)))
    entry=[packed((X>>i)&1)for i in range(36)]
    cmds=[];seen={};alltests=set()
    for i,line in enumerate(lines):
        x=line.split();op=x[0]
        if op.startswith(('APPEND','REGISTER')):continue
        wires=[int(y[1:]) for y in x if y[0]=='q']
        bits=[int(y[1:]) for y in x if y[0]=='b']
        cmds.append((i,op,wires,bits,bits[-1] if 'if' in x else None))
    for k in range(tries):
        rng=random.Random(243+k)
        bits={};q=entry[:];control=[True]
        for i,op,r,t,b in cmds:
            act=control[-1] and (b==None or bits[b])
            if op=='PUSH_CONDITION':control.append(act);continue
            if op=='POP_CONDITION':control.pop();continue
            if op in ('CCX','CCZ','CSWAP') and (b!=None or len(control)>1):alltests.add(i)
            if op=='HMR':
                bits[t[0]]=bool((rng.getrandbits(1) if k>1 else k) and act)
                if act:q[r[0]]=0
                continue
            if not act:continue
            if op=='BIT_STORE0':bits[t[0]]=False
            elif op=='BIT_INVERT':bits[t[0]]=not bits[t[0]]
            elif op=='X':q[r[0]]^=one
            elif op=='CX':q[r[1]]^=q[r[0]]
            elif op=='SWAP':q[r[0]],q[r[1]]=q[r[1]],q[r[0]]
            elif op=='CCX' or op=='CSWAP':
                a,y,c=r
                if op=='CSWAP':q[y]^=q[c]
                v=q[a]&q[y]
                if i in alltests and i not in seen:
                    B=q[:]+[one];B[c]=0
                    test1=solve(B,v);test2=solve(B,v^q[c])
                    seen[i]=None if test1==test2==None else [test1,test2]
                q[c]^=v
                if op=='CSWAP':q[y]^=q[c]
            elif op=='CCZ' and i not in seen:
                a,y,c=r;v=q[a]&q[y]&q[c]
                B=[one]+q+[t1&t2 for t1,t2 in itertools.combinations(q,2)]
                s=solve(B,v)
                seen[i]=None if s is None else [s.bit_count(),str(s)]
        assert q==entry
    return dict(tested=len(seen),total=len(alltests),unseen=sorted(alltests-set(seen)),hits=[(i,lines[i],m) for i,m in seen.items() if m is not None])
if __name__=='__main__':
    r=run(Path(sys.argv[1]),48)
    print(r);(root/'guards.json').write_text(json.dumps(r,indent=2)+'\n')
