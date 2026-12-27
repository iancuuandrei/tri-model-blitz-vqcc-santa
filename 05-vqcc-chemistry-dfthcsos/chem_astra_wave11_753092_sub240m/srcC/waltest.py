from stream import *
import subprocess
def wal(v,seed):
    r=39
    ids=[i for i in range(48)if i%8<7 and i not in (24,32,40)]
    rows=[]
    for h in range(H):
        row=0
        for p,j in enumerate(ids):
            t=(v[j]^(v[j]>>(h*8)))&255
            row|=((t>>1)^(127*(t&1)))<<(p*7)
        rows.append(row)
    n=r*7
    K=perp(rows,n);rng=Random(seed);size=min(56,len(K))
    sub=[];P={}
    while len(sub)<size:
        x=mul(rng.getrandbits(len(K)),K)
        if add(P,x,0) is None:sub.append(x)
    inp=[len(sub),r]+[sum(((x>>(j*7+i))&1)<<j for j in range(r)) for i in range(7) for x in sub]
    payload=(' '.join(map(str,inp))+'\n').encode()
    for cut in (23,):
        start=18
        out=subprocess.check_output([str(Path('planes.exe').resolve()),'3','21',str(start),str(seed),str(cut)],input=payload)
        for line in out.decode().splitlines():
            values=list(map(int,line.split()))
            raw=values[2+cut-start:]
            options=[(a,b,s,scatter(s,7))for a,b,s in zip(raw[::3],raw[1::3],raw[2::3])]
            print(values[:2+cut-start],len(span([v*m for a,b,s,m in options for v in (a,b)])),len(set(x[2]for x in options)),flush=True)
z=dict(np.load('green.npz'));w,G=stages(z,7087)
for k in range(3):wal(packed_table(deltas(w)[k],k,G),717+139*k)
