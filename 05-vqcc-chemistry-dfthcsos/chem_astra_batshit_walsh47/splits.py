# SPDX-License-Identifier: Apache-2.0
"""Raw-table ablation. Solve the actual mixed tensor at all three splits.
Check reconstruction on every valid cell, including both polarized self terms.
This screen does not schedule scratch wires and is not an admission receipt.
"""
import subprocess
from walsh import *
def selected(k,w,t):
    Y=wordcols(w[:,k*5:k*5+5]^(w[:,k*5-5:5*k] if k else 0))
    n=2**t-1;H=1219//(n+1)
    X=[matrix(x,t,H) for x in Y];basis={};ix=[];reach=[]
    excluded=[i for i in range(35) if k==0 and t==3 and i%7==6]
    for j,M in enumerate(X):
        if j in excluded:continue
        x=sum(v<<(n*i) for i,v in enumerate(M[:-1]))^((M[-1]&3)<<(n*(H-1)))
        a=add(basis,x,1<<len(ix))
        if a is None:ix.append(j);reach.append(1<<j)
        else:
            for i in bits(a^(1<<len(ix))):reach[i]^=1<<j
    if excluded:
        reach=[f^(sum(((f>>(j-1))&1)<<j for j in excluded)) for f in reach]
    return Y,[X[i] for i in ix],reach

def direct38(F,b,rng):
    # The full product plane objective of solve143, with variable
    # output rank. Lower the last relation if a full basis isn't found.
    p=[sum(((v>>(7*j+i))&1)<<j for j in range(b)) for i in range(7) for v in F]
    inp=(str(len(F))+' '+' '.join(map(str,p))+'\n').encode()
    exe=Path('split38.exe' if Path('split38.exe').exists() else 'relation.exe').resolve()
    for d in (b-12,b-14,b-16):
        start=min(14,d)
        cmd=[str(exe),'5','21',str(start),'532',str(b),str(d)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        proc.stdin.write(inp);proc.stdin.close()
        try:
            for line in proc.stdout:
                vals=list(map(int,line.split()))
                q=vals[2+d-start:]
                C=[(c,y,z) for y,z,c in zip(q[::3],q[1::3],q[2::3])]
                N=b*7-d
                data=[(c,y,z,sum(1<<(7*j) for j in bits(c))) for c,y,z in C]
                if len(span([v*m for c,y,z,m in data for v in (y,z)]))<N:continue
                for _ in range(120):
                    rng.shuffle(data);S={};used=[]
                    for c,y,z,m in data:
                        D=S.copy()
                        if add(D,y*m,1) is None and add(D,z*m,1) is None:
                            S=D;used.append((c,y,z))
                        if len(S)==N:return used,d
        finally:
            if proc.poll() is None:proc.terminate()
            proc.wait()
    raise ValueError('no paired 3+8 decomposition')
def solve_one(k,w,t):
    Y,X,reach=selected(k,w,t)
    n=2**t-1;H=1219//(n+1)
    rng=Random(170014+10*k+t)
    order=list(range(len(X)));out=[];dims=[]
    while order:
        b=min(len(order),{3:30,4:6,5:2}[t])
        for trial in range(100):
            rng.shuffle(order)
            I=order[:b]
            A=[sum(X[i][h]<<(j*n) for j,i in enumerate(I)) for h in range(H)]
            F=perp(A[:-1],n*b)
            if t==3:C,d=direct38(F,b,rng)
            elif t==4 and b==6:
                if len(F)!=15:continue
                C=None;d=14
                for phi,_ in nativext(F,n,b,15):
                    C=planes(phi,n,b,rng)
                    if C:break
                if not C and trial>=15:
                    C=planes(F[:12],n,b,rng);d=12
                if not C:continue
            elif t==4 and b==5:
                # Odd-dimensional rectangle, use one redundant coordinate.
                d=0;C=[]
                for j in range(5):
                    for i in range(0,14,2):C.append((1<<j,1<<i,2<<i))
                C.extend([(1,1<<14,0),(2,1<<14,0),(4,1<<14,0),(8,1<<14,0),(16,1<<14,0)])
                # Pair the odd leftover bits of two outputs by rotating
                # their 2 x 3 rectangle through three planes instead.
                C=[(1<<j,1<<i,2<<i) for j in range(5) for i in range(3,15,2)]
                for j in (0,2):C.extend([(1<<j,1,2),(2<<j,1,4),(3<<j,2,4)])
                C.extend([(16,1,2),(16,4,0)])
            elif t==5 and b==2:
                d=14;C=planes(F[:d],31,b,rng)
                if not C:continue
            else:raise ValueError((k,b,t))
            D=[v*sum(1<<(j*n) for j in bits(c)) for c,y,z in C for v in (y,z)]
            S=span(D)
            assert all(solve(S,x) is not None for x in A[:-1])
            mask=sum(3<<(j*n) for j in range(b))
            last=solve(span([x&mask for x in D]),A[-1]&mask)
            if last is None:continue
            L=[0]*len(D)
            for i,x in enumerate([solve(S,v) for v in A[:-1]]+[last]):
                for j in bits(x):L[j]|=1<<i
            out.extend((y,z,L[2*i],L[2*i+1],mul(c,[reach[j] for j in I])) for i,(c,y,z) in enumerate(C))
            dims.append(d);order=order[b:]
            break
        else:raise ValueError((k,t,b))
    # k0's two extra sign syndromes use low bits 0,1 times address bit 3.
    if k==0 and t==3:
        for i in (0,1):out.append(((170 if not i else 204)>>1,0,sum(1<<(j-1) for j in range(1,H+1,2)),0,1<<(27+7*i)))
    L=1<<t;mask=(1<<L)-1
    def lo(x):return ((x<<1)*sum(1<<(L*j) for j in range(H+1)))&ALL
    def hi(x):return sum(mask<<(L*(j+1)) for j in bits(x))&ALL
    rem=Y.copy();low2=[0]*35;high2=[0]*35
    for y,z,h,g,c in out:
        a,b=lo(y),lo(z);u,v=hi(g),hi(h)
        p=(a^u)&(b^v)
        assert p==((a&b)^(u&v)^(a&v)^(b&u))
        for i in bits(c):rem[i]^=p;low2[i]^=a&b;high2[i]^=u&v
    for v in rem:
        l=v&mask
        z=sum((((v>>(L*j))^l)&1)<<(j-1) for j in range(1,H+1))
        assert v==((l*sum(1<<(L*j) for j in range(H+1)))&ALL)^hi(z)
    return dict(k=k,split=f'{t}+{11-t}',output_rank=len(X),planes=len(out),annihilators=dims,
        polarized_high_rank=len(span(high2)),polarized_low_rank=len(span(low2)),
        mixed_and_self_verified_cells=1219*35,full_cache_ccx=len(out)+H+n-11,
        full_cache_qubits=47+H+n-11)
if __name__=='__main__':
    w=np.load('inherited/guarded.npz')['angle_words']
    rec=[]
    for t in (5,4,3):
        for k in range(15):
            r=solve_one(k,w,t);print(r,flush=True);rec.append(r)
            Path('splits.json').write_text(json.dumps(rec,indent=2)+'\n')
