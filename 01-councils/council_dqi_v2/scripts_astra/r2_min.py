"""Prove the two restricted lower bounds with an independent closure enumerator."""
from r2_base import *
from r2_rank import canonical
import tempfile,subprocess
def make():
    X=variables(6)
    M8=[sum(((F3.mul(1<<i,1<<j)>>k)&1)<<(3*i+j)for i in range(3)for j in range(3))for k in range(3)]
    def outer(u,v):return sum((u>>i&1)*v<<(3*i) for i in range(3))
    A=[outer(u,v) for u in range(1,8) for v in range(1,8)]
    allspaces=sorted(set(tuple(canonical([*M8,*x]))for x in itertools.combinations(A,3)))
    viable=[x for x in allspaces if len(x)==6 and rank([v for v in A if mod(v,x)==0])==6]
    assert len(viable)==105
    raw=[outer(a,b) for a,b in [(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]]
    assert tuple(canonical(raw)) in viable
    def norm(x):
        a,b=x&7,x>>3
        return F3.mul(a,a)^F3.mul(a,b)^F3.mul(5,F3.mul(b,b))
    def w(x):return fieldinv(F3,norm(x))
    def inv(x):return F3.mul((x&7)^(x>>3),w(x))^(F3.mul(x>>3,w(x))<<3)
    mon=[X[i]&X[3+j] for i in range(3)for j in range(3)]
    data=[len(viable)]
    for V in viable:
        data.extend(X+[word(mon,v) for v in V]+coords(w,6,3)+coords(inv,6,6))
    # Verify the full first-gate orbit partition independently. Canonical
    # reps can differ from another program's choices within a plane.
    seen=set();reps=[];counts=[]
    for i,j in itertools.combinations(range(1,64),2):
        if i^j<j or (i,j) in seen:continue
        reps.append(word(X,i)&word(X,j))
        old=len(seen)
        for a,b,t,swap in itertools.product(range(1,8),range(1,8),range(3),range(2)):
            def image(n):
                u=F3.mul(a,F3.pow(n&7,1<<t));v=F3.mul(b,F3.pow(n>>3,1<<t))
                return (u<<3|v) if swap else (v<<3|u)
            def tm(k):return sum(parity(k&image(1<<l))<<l for l in range(6))
            m,n=tm(i),tm(j);p,q,_=sorted((m,n,m^n));seen.add((p,q))
        counts.append(len(seen)-old)
    assert len(seen)==651
    data.extend(X+coords(lambda x:F3.mul(x&7,x>>3),6,3)+[len(reps)]+reps)
    return data,dict(base_spaces=len(viable),raw_span_index=viable.index(tuple(canonical(raw))),orbit_sizes=counts,
        planes_represented=len(seen),span_eligible_rank_ones=dict(collections.Counter(sum(not mod(v,g) for v in A) for g in viable)))
def main():
    data,d=make();print(d,flush=True)
    with tempfile.TemporaryDirectory(dir=BASE,prefix='mc-') as name:
        p=Path(name).resolve();assert p.parent==BASE and p.name.startswith('mc-')
        ext='min.exe' if os.name=='nt' else 'min'
        f=p/'words.txt';f.write_text(' '.join(f'{x:x}'for x in data))
        subprocess.run(['g++','-std=c++17','-O3',str(BASE/'r2_min.cpp'),'-o',str(p/ext)],check=True)
        s=subprocess.run([str(p/ext),str(f)],check=False,capture_output=True,text=True)
        print(s.stdout,s.stderr,s.returncode,flush=True)
        assert s.returncode==0
        for line in s.stdout.splitlines():
            l=line.split();d.update({a:int(b) for a,b in zip(l[::2],l[1::2])})
        assert d['hits']==d['dim11']==0
        assert sum(d[k] for k in ('dependent','dim8','dim9','dim10','dim11'))==2667*d['orbits']
        if os.name=='nt':
            counters=(ctypes.c_ubyte*144)()
            assert k.QueryInformationJobObject(job,9,ctypes.byref(counters),144,None)
            d['peak_process_commit']=size.from_buffer(counters,128).value
        dump('min.json',d)
if __name__=='__main__':main()
