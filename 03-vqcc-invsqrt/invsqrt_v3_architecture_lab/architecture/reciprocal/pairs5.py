"""Paired signs. No midpoint remainder is required at the row boundary."""
from direct_bound import *
from budget import zero_step
import tempfile,subprocess
def verify():
    with tempfile.TemporaryDirectory(dir=here)as folder:
        folder=Path(folder)
        exe=folder/'pair.exe'
        subprocess.run(['g++','-O3','-std=c++17',str(here/'pairs5.cpp'),'-o',str(exe)],check=True)
        a=np.load(here/'state5.npy',mmap_mode='r')
        assert len(a)==N
        a.tofile(folder/'data.bin')
        info=json.loads(subprocess.check_output([str(exe),str(folder/'data.bin')]))
        assert info['matched']==info['inverse_ok']==N
        (here/'pairs5.json').write_text(json.dumps(info,indent=2)+'\n')
        print('full domain',info['matched'],info['inverse_ok'],flush=True)
def bound():
    info=json.loads((here/'price5.json').read_bytes())
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,32768)])
    n,q,k=inputs(x,5);c=(2*q+1)<<4
    a=np.zeros_like(n);r=n-c*c
    fixed=[(1<<len(x))-1]+word(q,5)+word(k,4)+[pack(k==9)]
    old=fixed+word(r,17)
    rows=[]
    for j in range(0,20,2):
        p=j//2;h=1<<(19-j)
        minus=(r<0).astype(np.int64)
        s=1-2*minus
        move=(np.where(minus,~r,r)>=s*(threshold(c,a+s*h)-threshold(c,a))).astype(np.int64)
        a+=s*(1+move*2)*(h>>1)
        r=n-threshold(c,a)
        fixed=fixed+[pack(minus),pack(move)]
        w=info['rows'][j+1]['r_width']
        old_w=info['rows'][j-1]['r_width']if j else 17
        new=fixed+word(r,w)
        row=dict(j=j,width=w)
        for tag,l,u,v in [('forward',j,old,new),('reverse',j+1,new,old)]:
            parts={}
            for side,what,offs,cc,aa,neg,lab,b,bp in cubes(l,True):
                if side!=tag:continue
                z=offs[None,:]+np.arange(1<<what['p'])[:,None]
                if tag=='forward':
                    # z is the mathematical midpoint difference, used only
                    # to evaluate the one-bit branch predicate for this proof.
                    far=(z<0)==neg
                    low=threshold(cc,aa+(1-2*neg)*(h>>1))
                    high=threshold(cc,aa+(1-2*neg)*(3*h>>1))
                    z=z+bp-np.where(far,high,low)
                    add_terms(parts,((z<<1)|far).ravel(),w+1)
                else:
                    first=1-(lab&1)if j==0 else (lab>>1)&1
                    pre=threshold(cc,aa-(1-2*first)*h)
                    add_terms(parts,(z+b-pre).ravel(),old_w)
            lb,proof=degree_bound(parts)
            z=sum(zero_step(u,v))
            row[tag]=dict(rank=z,degree=lb,min=max(lb,z),evidence=proof)
        rows.append(row);old=new
    fw=sum(r['forward']['min']for r in rows);rev=sum(r['reverse']['min']for r in rows)
    out=dict(assumption='Four-way transitions. Expose both decisions as an affine recoding, q, scale and the new remainder. No nonlinear history between pairs. No bitwise addend required. Only a lower bound.',
       forward=fw,reverse=rev,minimum=fw+rev,cap=info['budget_lt'],rows=rows)
    (here/'paired_bound.json').write_text(json.dumps(out,indent=2)+'\n')
    print(fw,rev,fw+rev,flush=True)
if __name__=='__main__':verify();bound()

