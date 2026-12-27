# SPDX-License-Identifier: Apache-2.0
"""Post-synthesis obstruction on a compiler's OWN freshly generated internal
4+7 dictionary. No solution is returned to the synthesis path. A witness is
a difference of complete banks which forces one coefficient even after all
product groups and all dead angles of both neighbors can change together."""
from linear import *
from archive import dump
def dictionary(path):
    # The low components are derived solely from the four address bits.
    atom={0:0xaaaa,1:0xcccc,2:0xf0f0,3:0xff00}
    out=[]
    for line in path.read_text().splitlines():
        p=line.split()
        if not p or p[0]!='s':continue
        pos=p.index('*');stop=p.index('>')if '>' in p else len(p)
        def lo(seq):
            return reduce(xor,(atom.get(int(q),0)for q in seq if q!='~'),0)
        x=lo(p[3:pos]);y=lo(p[pos+1:stop]);t=int(p[1])
        if t>=46:atom[t]=x&y;continue
        mask=(1<<(t-11))|sum(1<<(int(q)-11)for q in p[stop+1:])
        fan=sum(1<<(15*j)for j in bits(mask))
        out.append((fan*((x^(-(x&1)))>>1&32767),fan*((y^(-(y&1)))>>1&32767)))
    return out
def run(path,folder,output):
    z=np.load(path);w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    reports=[]
    for k in CODED:
        P=dictionary(Path(folder)/f'angle_k_{k}.plan')
        L=[a for v in P for a in v];spanL=span(L)
        dif=w[:,5*k:5*k+5]^w[:,5*k-5:5*k]
        holes=dead[:,5*k:5*k+5]|dead[:,5*k-5:5*k]
        R=[];H=[]
        for h in range(76):
            X=dif[16*h:16*h+16];v=wordcols(X^X[0])
            R.append(sum((x>>1)<<(15*i)for i,x in enumerate(v)))
            H.append([((1<<(a-1)) if a else 32767)<<(15*(j*7+b)) for a,j in zip(*[list(map(int,l))for l in np.where(holes[16*h:16*h+16])]) for b in range(7)])
        order=sorted(range(76),key=lambda h:len(H[h]))
        witnesses={};pairs=0
        for g in order[:6]:
            for h in order:
                if h==g:continue
                pairs+=1
                S=spanL.copy();dep=0
                for a in H[h]+H[g]:
                    q=add(S,a,0)
                    if q is not None:dep|=q
                u=solve(S,R[h]^R[g]);assert u is not None
                if len(spanL)==len(L):
                    for idx in bits(u&~dep):
                        witnesses.setdefault(idx//2,[g,h,idx&1])
                if len(witnesses)==len(P):break
            if len(witnesses)==len(P):break
        row=dict(k=k,products=len(P),dictionary_rank=len(spanL),unavoidable=len(witnesses),tested_pairs=pairs,witness=witnesses)
        print(k,len(P),len(spanL),len(witnesses),pairs,flush=True)
        reports.append(row)
    dump(output,reports)
if __name__=='__main__':run(*sys.argv[1:])