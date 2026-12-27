"""Lowtof DIV on 43 wires. Omit the first divided sign and fold the
exceptional A=1820 through a low-only complement. All gates are involutions.
No arbitrary rotations or HMR in this *division kernel*. Readout is separate."""
from r2_env import *
import reflection as R
class Ops:
    def __init__(self):
        self.ops=[];self.detail=[];self.start=0
    def mark(self,label):
        c=Counter(g for g,d in self.ops[self.start:])
        self.detail.append((label,dict(c)));self.start=len(self.ops)
    def gate(self,*v):
        assert len(set(v))==len(v)
        self.ops.append((('','X','CX','CCX')[len(v)],v))
    def xor(self,a,b):
        if a is True:self.gate(b)
        elif a is not None:self.gate(a,b)
    def dirty(self,cs,t):
        n=len(cs)
        if n<=2:
            self.gate(*cs,t);return
        ds=[j for j in range(43) if j not in cs and j!=t][:n-2]
        assert len(ds)==n-2
        w=ds+[t]
        tail=[(cs[i],w[i-2],w[i-1]) for i in range(2,n)]
        for op in tail[::-1]:self.gate(*op)
        self.gate(cs[0],cs[1],w[0])
        for op in tail:self.gate(*op)
        for op in tail[:-1][::-1]:self.gate(*op)
        self.gate(cs[0],cs[1],w[0])
        for op in tail[:-1]:self.gate(*op)
    def fan(self,ctl,targets):
        p=targets[0]
        for x in targets[1:]:self.gate(p,x)
        for cs,zero in ctl:
            for z in zero:self.gate(z)
            self.dirty(cs,p)
            for z in zero:self.gate(z)
        for x in targets[1:]:self.gate(p,x)
    def add(self,A,B,cin):
        # No clean adder wire. After making b_i^a_i (i>=1) and the
        # descending adjacent XORs, a_i accumulates a_i XOR carry_i.
        n=len(B);assert len(A)==n
        self.xor(A[-1],B[-1])
        if n==1:self.xor(cin,B[0]);return
        assert all(type(v)==int for v in A[:-1])
        for j in range(1,n-1):self.gate(A[j],B[j])
        for j in range(n-2,0,-1):self.gate(A[j],A[j+1] if j+1<n-1 else B[-1])
        def carry0():
            t=A[1] if n>2 else B[-1]
            self.xor(cin,t)
            self.xor(cin,A[0]);self.xor(cin,B[0])
            self.gate(A[0],B[0],t)
            self.xor(cin,A[0]);self.xor(cin,B[0])
        carry0()
        for j in range(1,n-1):self.gate(A[j],B[j],A[j+1] if j+1<n-1 else B[-1])
        for j in range(n-2,0,-1):
            self.gate(A[j],B[j])
            if j==1:carry0()
            else:self.gate(A[j-1],B[j-1],A[j])
        for j in range(1,n-2):self.gate(A[j],A[j+1])
        for j in range(n-1):self.gate(A[j],B[j])
        self.xor(cin,B[0])
    def shifted(self,width,p):
        def dig(j):return True if j==0 else 26+j if 1<=j<=12 else None
        if p>=0:
            self.add([dig(i-p) for i in range(p+1,width)],list(range(p+1,width)),p)
            self.gate(p)
        else:self.add([dig(i-p) for i in range(width)],list(range(width)),dig(-1-p))
def circuit():
    c=Ops()
    for p in (15,14):
        for j in range(p,27):c.gate(j)
        c.shifted(27,p)
        for j in range(p,27):c.gate(j)
    c.mark('F minus 3D * 2^14 mod 2^27')
    A=list(range(27,39));edge=1820
    less=[]
    for j in range(12):
        if (edge>>j)&1:
            less.append((A[j:],[A[j]]+[A[k] for k in range(j+1,12) if not(edge>>k&1)]))
    zeros=[a for k,a in enumerate(A) if not(edge>>k&1)]
    # For A<edge the sign is positive, so subtract using bit complements.
    c.fan(less,list(range(13,27)))
    c.fan([(A+[26],zeros+[26])],list(range(13,26)))
    c.mark('first frame')
    c.shifted(27,13);c.mark('first row')
    c.fan([(A+[26],zeros)],list(range(13,26)))
    c.fan(less,list(range(13,27)));c.mark('exit frame')
    for j in range(1,24):
        p=13-j;w=27-j
        for t in range(max(p,0),w):c.gate(w,t);c.gate(t)
        c.shifted(w,p)
        for t in range(max(p,0),w):c.gate(w,t);c.gate(t)
        c.mark('row '+str(j+1))
    return c
def main():
    c=circuit();counts=Counter(a for a,d in c.ops)
    info={};seen=set();mismatches=Counter()
    for x in chunks(65536):
        n,k=norm(x)
        d,z,q,r=R.root(n);F=(q<<2)+((r&7)>>1)
        Y=R.div(d,q,r)
        a=d>>1
        w=words(F,27)+words(a,12)+words(k,4);base=w[:]
        g=F-(d<<14)*3
        b1=(g>=0).astype(I)
        assert np.all(b1[a!=1820]==(a[a!=1820]<1820))
        v=R.sx(g+(1-2*b1)*(d<<13),27)
        assert np.all(b1[a==1820]==(v[a==1820]<0))
        for j in range(1,24):v=R.sx(v+np.where(v>=0,-1,1)*R.scaled(d,13-j),27-j)
        one=(1<<len(x))-1
        for op,t in c.ops:opdata(op,t,w,one)
        code=bits_to_w(w[:27],len(x))
        b=(a<1820)|((a==1820)&((code>>26)==1))
        read=(1<<25)+(b.astype(I)<<24)+((~(code>>3))&((1<<24)-1))
        assert np.array_equal(read,Y)
        assert np.array_equal(code&7,v&7)
        assert w[27:]==base[27:]
        for op,t in reversed(c.ops):opdata(op,t,w,one)
        assert w==base
        for y in np.unique(b1[a==1820]):seen.add(int(y))
        t=reference(x)
        angles=load(LOW/'lowtof.json')['fit']['angles']
        theta=np.zeros_like(x)
        for j,u in enumerate(angles):theta+=(((read<<k)>>j)&1)*np.int64(u if u<1<<63 else u-(1<<64))
        check(info,'logical_readout',x,theta,t)
    assert seen=={0,1} and info['logical_readout']['margin']==17348404
    out=dict(ops=counts,peak=43,round_trip_CCX=2*counts['CCX'],row_cost=c.detail,measurement_signs=0,
             residue_mismatches=0,readout=info,restore_mismatches=0,N=N,
             optimistic_score_ignoring_all_non_DIV_products=43*(counts['CCX']*2+price(17348404,33,1)))
    print(counts,out['optimistic_score_ignoring_all_non_DIV_products'],info,c.detail[:4])
    report('refold',out,[HERE/'reflection.py',LOW/'lowtof.json'])
if __name__=='__main__':main()
