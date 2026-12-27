# SPDX-License-Identifier: Apache-2.0
from linear import *
import subprocess
def data(k,w):
    T=[v for i,v in enumerate(targets(w,k)) if i%7<6]
    rows=[]
    for h in range(1,153):
        r=[(t^(t>>(h*8)))&255 for t in T]
        rows.append(sum(((x>>1)^(127*(x&1)))<<(j*7) for j,x in enumerate(r)))
    B=perp(rows[:-1],210)
    p=[sum(((v>>(7*j+i))&1)<<j for j in range(30)) for i in range(7) for v in B]
    return rows,(str(len(B))+' '+' '.join(map(str,p))+'\n').encode()
def run(k,words,trials=16,bits0=20,start=14,seed=532):
    rows,words_in=data(k,words)
    p=subprocess.Popen([str(Path('relation.exe').resolve()),str(trials),str(bits0),str(start),str(seed)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    p.stdin.write(words_in); p.stdin.close()
    rng=Random(seed+73*k)
    for line in p.stdout:
        r=list(map(int,line.split()));stats=r[:20-start];q=r[20-start:]
        ps=[(a,b,sum(1<<(7*j) for j in bits(c)),c) for a,b,c in zip(q[::3],q[1::3],q[2::3])]
        rank=len(span([v*fan for a,b,fan,c in ps for v in (a,b)]))
        print(k,stats,'dim',rank,flush=True)
        if rank<192:continue
        for t in range(500):
            rng.shuffle(ps)
            S={};used=[];cols=[]
            for a,b,fan,c in ps:
                T=S.copy()
                if add(T,a*fan,1<<len(S))!=None or add(T,b*fan,2<<len(S))!=None:continue
                S=T;used.append((a,b,c));cols.extend((a*fan,b*fan))
            if len(S)!=192:continue
            R=span(cols)
            B=[0]*192
            for i,h in enumerate(rows[:-1],1):
                m=solve(R,h);assert m is not None
                for j in bits(m):B[j]|=1<<i
            mask=sum(3<<(j*7) for j in range(30))
            m=solve(span([x&mask for x in cols]),rows[-1]&mask)
            assert m is not None
            for j in bits(m):B[j]|=1<<152
            ans=[(a<<1,b<<1,B[2*j+1],B[2*j],c) for j,(a,b,c) in enumerate(used)]
            p.terminate();p.wait()
            return ans,dict(k=k,trial=stats[0],stats=stats,rank=rank,pairtrial=t,seed=seed,dim=start,width=bits0)
    assert p.wait()==0
if __name__=='__main__':
    words=np.load(os.environ['LOAD_NPZ'])['angle_words']
    trials,b,start,*ks=map(int,sys.argv[1:])
    for k in ks:
        found=run(k,words,trials,b,start)
        if found:Path(f'paired{k}.json').write_text(json.dumps(found)+'\n')


