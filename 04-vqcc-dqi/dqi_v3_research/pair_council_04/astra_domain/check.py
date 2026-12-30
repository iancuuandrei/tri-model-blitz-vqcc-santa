# SPDX-License-Identifier: Apache-2.0
"""Independent selector constraints and a smaller F3 on the local gate simulator."""
import sys,json,hashlib,itertools
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import psutil

HERE=Path(__file__).resolve().parent
CHAIR=HERE.parent/'chair'
sys.path.insert(0,str(CHAIR))
from three_factor import F3,samples,execute,weighted,np
from cubic import ETA,OMEGA,OFFSET,AS
from boolean import mul
from retain import B2,B6,B12,D2,D6,Dext, c,a6,split,basis,div,power,N,H,put,eval_form,mix

assert B2==[1,OMEGA]
def tr4(x):
    return x^power(x,4)^power(x,16)
def linear_bit(forms,bit):
    return sum(1<<j for j,x in enumerate(forms) if (x>>bit)&1)
def projection():
    # r=u+c*v. Tr_64/4(N(r))=Tr_64/4(u^2+(c^2+c)v^2)+Tr_64/4(u*v).
    # In a 3-coordinate basis over GF(4) the last trace takes three products.
    U,V=zip(*(split(x,c,64) for x in B12))
    prog=[]
    for j,(u,v) in enumerate(zip(U,V)):
        put(prog,1<<j,0,D2[tr4(mul(u,u)^mul(mul(c,c)^c,mul(v,v)))])
    for i in range(3):
        L=[Dext[u]>>(2*i) for u in U]
        R=[D2[tr4(mul(power(a6,i),v))] for v in V]
        a,b=[linear_bit(L,k) for k in range(2)]
        d,e=[linear_bit(R,k) for k in range(2)]
        # omega^2=omega+1. (a+b*omega)(d+e*omega) = ad+be + omega*(ad+(a+b)(d+e)).
        put(prog,a,d,3);put(prog,b,e,1);put(prog,a^b,d^e,2)
    return prog
def paired_basis(base,beta):
    # Find a basis of pairs (b,beta*b) over GF(2). Search only over basis vectors and sums.
    def extend(stack,span):
        if len(stack)==len(base):return stack
        for b in cand:
            v=mul(beta,b)
            if b in span or v in span or (b^v) in span:continue
            val=extend(stack+[b,v],{u^a for a in (0,b,v,b^v) for u in span})
            if val:return val
    cand=base+[u^v for u,v in itertools.combinations(base,2)]
    ans=extend([],{0})
    assert ans and len(basis(ans))==(1<<len(base))
    return ans
def section(base,square=False):
    # C(v)=OFFSET+A*v_0+B*v_1. Group v_0+beta*v_1 with two coordinates at a time.
    A=1^OFFSET;B=power(ETA,8)^OFFSET
    beta=div(B,A)
    assert beta in D6 and A in D6 and OFFSET in D6
    m=len(base)
    post=(lambda v:v) if m==12 else D6.__getitem__
    pairs=paired_basis(base,beta)
    lookup=basis(pairs)
    inp=[mul(x,x) for x in base] if square else base
    forms=[lookup[x] for x in inp]
    prog=[]
    for j,x in enumerate(inp):put(prog,1<<j,0,post(mul(OFFSET,x)))
    for i in range(0,m,2):
        u,v=[linear_bit(forms,i+k) for k in (0,1)]
        x,y=[mul(A,b) for b in pairs[i:i+2]]
        put(prog,u,1<<m,post(x^y))
        put(prog,v,2<<m,post(y^mul(beta,y)))
        put(prog,u^v,3<<m,post(y))
    return prog,pairs

PROJ=projection()
SEC12,PAIRS12=section(B12)
SEC6,PAIRS6=section(B6,True)
def cost(prog):return sum(bool(b) for _,b,_ in prog)
def verify_forms():
    assert [cost(P) for P in [PROJ,SEC12,SEC6,N,H]]==[9,18,9,15,30]
    total=0
    for x in range(4096):
        assert eval_form(PROJ,x)==D2[tr4(power(x,65))]
        for v in range(4):
            k=OFFSET ^ ((1^OFFSET) if v&1 else 0) ^ ((power(ETA,8)^OFFSET) if v&2 else 0)
            assert eval_form(SEC12,x|(v<<12))==mul(x,k)
            if x<64:
                assert mix(eval_form(SEC6,x|(v<<6)),B6)==mul(power(mix(x,B6),2),k)
        if not x or power(x,1365)==1:
            v=eval_form(PROJ,power(x,7));t=eval_form(SEC12,power(x,152)|(v<<12))
            w=eval_form(SEC6,eval_form(N,x)|(v<<6))
            assert power(x,455)==B2[0]*(v&1)^B2[1]*(v>>1)
            assert power(t,3)==x and mix(w,B6)==power(t,4030)
            assert eval_form(H,t|(w<<12))==power(t,4094)
            total+=1
    assert total==1366
    return dict(all_inputs=4096,section12=4*4096,section6=4*64,cubes_including_zero=total,
                costs=[cost(P) for P in [PROJ,SEC12,SEC6,N,H]],bases=[PAIRS6,PAIRS12])

class DomainF3(F3):
    def compare(self,x,y,flag,erase):
        # Carry out of x + complement(y). Clean low carries are erased with HMR;
        # dirty high carries are undone by the inverse majority circuit.
        h=min(11,len(self.free))
        assert h>=1
        for w in y:self.x(w)
        low=self.alloc(h) if h>1 else [self.alloc()]
        self.ccx(x[0],y[0],low[0])
        def prev(j):return low[j-1] if j<=h else x[j-1]
        for j in range(1,12):
            p=prev(j)
            self.cx(x[j],p);self.cx(x[j],y[j])
            if j<h:
                self.cx(x[j],low[j]);self.ccx(p,y[j],low[j])
            elif j<11:self.ccx(p,y[j],x[j])
            elif not erase:
                self.cx(x[j],flag);self.ccx(p,y[j],flag)
            else:
                self.measure(flag);self.pay(x[j]);self.pay(p,y[j]);self.finish_measure()
        for j in range(11,0,-1):
            p=prev(j)
            if j<h:
                self.measure(low[j]);self.pay(x[j]);self.pay(p,y[j]);self.finish_measure()
            elif j<11:self.ccx(p,y[j],x[j])
            self.cx(x[j],y[j]);self.cx(x[j],p)
        self.remove_and(low[0],x[0],y[0])
        for w in y:self.x(w)

    def max_xor(self,d,t,u,out):
        def mix3():self.addmap(t,u,lambda x:mul(OMEGA,x))
        self.add(u,t);self.add(d,u);mix3();self.add(t,d);self.add(u,t)
        first=self.alloc()
        self.compare(t,d,first,False);self.swap(d,t,first)
        last=self.alloc()
        self.compare(u,d,last,False)
        self.add(d,out);self.add(d,u);self.add(u,out,last);self.add(d,u)
        self.compare(u,d,last,True)
        self.swap(d,t,first);self.compare(t,d,first,True)
        self.add(u,t);self.add(t,d);mix3();self.add(d,u);self.add(u,t)

    def select(self,d,P,q,out):
        # Same normalization and same interface as chair/three_factor.py.
        M=self.product
        j=M(P,0,P,1)
        n,w,h=self.inversion(q)
        rho=M(j,0,h,1)
        self.linear(rho,AS,True)
        assert not self.v[rho[0]]
        self.x(rho[0]);z=M(rho,0,q,0);self.x(rho[0])
        self.linear(rho,AS)
        M(j,0,h,1,erase=rho);self.clear_inv(q,n,w,h);M(P,0,P,1,erase=j)
        self.stage("Artin-Schreier")
        a=M(z,0,z,1)
        r=M(a,0,z,2)
        v=self.form(PROJ,r,2)
        y=M(a,3,z,7)
        t=self.form(SEC12,y+v,12)
        n=self.form(N,z,6)
        w=self.form(SEC6,n+v,6)
        h=self.form(H,t+w,12)
        u=M(P,0,h,0)
        self.stage("two-bit cube branch and inverse norm")
        self.max_xor(d,t,u,out)
        self.stage("mixed carries and flag phases")
        M(P,0,h,0,erase=u)
        self.form(H,t+w,12,h);self.form(SEC6,n+v,6,w);self.form(N,z,6,n)
        self.form(SEC12,y+v,12,t)
        M(a,3,z,7,erase=y);self.form(PROJ,r,2,v)
        M(a,0,z,2,erase=r);M(z,0,z,1,erase=a)
        self.clear_z(P,q,z)
        self.stage("cleanup")
def gate_check(raw):
    forms=verify_forms()
    print("verified forms",forms,flush=True)
    ref=json.loads((CHAIR.parent/'receipts'/'three_factor.json').read_text())['VERIFIED']
    rows=np.vstack([raw[:,32:35],samples(True)])
    digest=hashlib.sha256(rows.tobytes()).hexdigest()
    assert digest==ref["x_sha256"] and len(rows)==118821
    fw,bw=execute(DomainF3,rows)
    assert fw['Q']==bw['Q']==876
    return dict(forms=forms,forward=fw,reverse=bw,rows=len(rows),weighted=102400,
                same_directed=40,extra_directed=len(rows)-102440,x_sha256=digest,
                value_or_reset_errors=0,unpaid_HMR=0,
                weighted_HMR_coefficients=102400*(fw["ops"]["HMR"]+bw["ops"]["HMR"]),
                T_both=fw["T"]+bw["T"],delta_from_three_factor=ref["T_both"]-fw["T"]-bw["T"])

def mixed_words(raw):
    from check import vmul,pack,terms
    from boolean import Circuit
    from three_factor import np
    # Extra supports include single MSB differences, intervals at both ends, and every k.
    top_rows=[[0]*(35-k)+list(range(4096-k,4096)) for k in range(36)]
    low_rows=[[0]*(35-k)+list(range(1,1+k)) for k in range(36)]
    X=np.vstack([raw[:,:35],np.array(top_rows+low_rows,dtype=np.uint16)])
    assert np.all(X[:,1:]>=X[:,:-1])
    n=len(X)
    e=np.zeros(n,dtype=np.uint16)
    top=[None]*36;second=[None]*36;top[35]=second[35]=e
    for j in reversed(range(35)):
        top[j]=top[j+1]^X[:,j]
        second[j]=second[j+1]^vmul(X[:,j],top[j+1])
    rows={}
    for j in range(0,34,2):
        r=35-j
        A,B,F,G=top[j],second[j],top[j+2],second[j+2]
        a,b=X[:,j],X[:,j+1]
        assert np.all((a==0)|(a<b))
        if r==3:assert not G.any()
        inp=pack(np.column_stack([A,B,F,G]))
        out=pack(np.column_stack([a^b,vmul(a,b),F,G]))
        tags=[]
        for rev in (False,True):
            t=Circuit(out if rev else inp,n,terms)
            s,p,c,d=t.words
            if rev:t.product(s,0,c,0,target=p)
            if r>3:t.add(d,p)
            t.add(c,s)
            if not rev:t.product(s,0,c,0,target=p)
            assert [t.v[12*k:12*k+12] for k in range(4)]==(inp if rev else out)
            assert t.o['CCX']==42 and t.o["HMR"]==0 and t.pending is None
            assert len(t.spare)==37 and not any(t.v[48:])
            tags.append(dict(ops=dict(t.o),hash=t.hash.hexdigest()))
        rows[r]=dict(forward=tags[0],backward=tags[1],Q=840 if j<6 else 855-3*j)
    return dict(rows_per_level=n,weighted=102400,directed=len(X)-102400,
                support_sha256=hashlib.sha256(X.tobytes()).hexdigest(),
                by_degree=rows,peak_Q=max(v['Q'] for v in rows.values()),scratch=0,HMR=0,
                errors=0,T_per_use=42,T_both_per_degree=84)

exp=[1]
for _ in range(4094):
    b=exp[-1]
    exp.append((b<<1) ^ (0x1053 if b&2048 else 0))
assert len(set(exp))==4095 and 0 not in exp and mul(exp[-1],2)==1
log=[-1]*4096
for k,b in enumerate(exp):log[b]=k
exp+=exp
def pwr(x,j):
    return 1 if not j else (exp[(log[x]*j)%4095] if x else 0)
@lru_cache(maxsize=16384)
def eval_rank(m,es):
    basis={}
    for e in es:
        v=[pwr(x,e) for x in range(m)]
        for t in range(m):
            if not v[t]:continue
            u=basis.get(t)
            if u is None:
                z=4095-log[v[t]]
                basis[t]=[log[exp[z+log[a]]] if a else -1 for a in v]
                break
            c=log[v[t]]
            for j in range(t,m):
                if u[j]>=0:v[j]^=exp[c+u[j]]
    return len(basis)
def canonical(es):
    return min(tuple(sorted(red(e<<b) for e in es)) for b in range(12))

def mask_values(d):
    for k in range(d+1):
        for p in itertools.combinations(range(12),k):
            yield sum(1<<j for j in p)
def red(x):
    return (x-1)%4095+1 if x else 0
def expansion(i,j):
    k=j
    while True:
        yield red(i+k),red(2*j-k)
        if not k:break
        k=(k-1)&j

def interpolation(d,n):
    # Rows are grouped by the residue i+2j. Within each group, a power S^u
    # determines Y^v uniquely. The groups have disjoint support over the full field.
    order=sorted(mask_values(d),key=lambda u:(u.bit_count(),u))
    num={u:k for k,u in enumerate(order)}
    B=defaultdict(dict)
    count=0
    for i in mask_values(d):
        for j in mask_values(d-i.bit_count()):
            count+=1
            g=(i+2*j)%4095
            v=0
            for u,a in expansion(i,j):
                assert a==(g-u)%4095 and u<4095
                v^=1<<num[u]
            b=B[g]
            while v:
                k=v.bit_length()-1
                if k not in b:
                    b[k]=v
                    break
                v^=b[k]
            else:raise AssertionError((g,i,j))
    lead=defaultdict(list)
    for g,b in B.items():
        for k in b:lead[order[k]].append((g-order[k])%4095)
    digest=hashlib.sha256()
    groups=Counter()
    for u,es in sorted(lead.items()):
        assert len(set(es))==len(es)
        # Exponents are defined modulo 4095 *only* for positive exponents.
        # The zero exponent is a constant including on input Y=0.
        if eval_rank(1<<n,canonical(es))!=len(es):return None
        digest.update((str([u,sorted(es)])+"\n").encode())
        groups[len(es)]+=1
    assert count==sum(k*v for k,v in groups.items())
    return dict(binary_degree=d,low_bits=n,rank=count,groups=sorted(groups.items()),
                powers_sha256=digest.hexdigest())

def cubes():
    # The same U works for all ordered pairs in each relevant small alphabet.
    proofs=[]
    for d in range(1,11):
        L=1<<(12-d)
        U=[j*L+k for j in range(1<<d) for k in (0,L-1)]
        assert len(set(U))==1<<(d+1) and U[0]==0 and U[1]==L-1 and U[-1]==4095
        R=[x for x in range(L,4096) if x%L not in (0,L-1)][:32]
        assert len(R)==32 and not set(U).intersection(R)
        pairs=1+(L-1)*(L-2)//2
        proofs.append(dict(d=d,L=L,points=len(U),pairs=pairs,rank_at_least=(pairs-1).bit_length(),
                           reserve=R))
    dim=[]
    for r in range(3,36,2):
        N=4096-r+2
        k=1+N*(N-1)//2
        assert (k-1).bit_length()==23
        dim.append((r,k))
    return dict(ordered_pairs_by_r=dim,cube_witnesses=proofs)
def main():
    raw=weighted(full=True)
    ref=json.loads((CHAIR.parent.parent/'pair_council_03'/'RESULTS.json').read_text(encoding="utf-8-sig"))
    assert hashlib.sha256(raw.tobytes()).hexdigest()==ref["VERIFIED"]["shared_fixture_sha256"]
    v=gate_check(raw)
    print("gate counts",v["T_both"],v["delta_from_three_factor"],flush=True)
    results=dict(F3=v,source_rows_sha256=ref["VERIFIED"]["shared_fixture_sha256"])
    mixed=mixed_words(raw)
    print("mixed words",mixed["rows_per_level"],mixed["T_both_per_degree"],flush=True)
    results.update(mixed=mixed,algebra=cubes())
    for d in (4,3,2):
        test=interpolation(d,12-d)
        if test:
            results['interpolation']=test
            print("rank",test,flush=True)
            break
    assert 'interpolation' in results
    receipt=dict(VERIFIED=results,PROJECTED=dict(global_cost=None,global_score=None,
        build=False,remaining="H and selection from D for F35 through F5, both directions"))
    (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":main()
