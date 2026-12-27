"""Two-clean reverse adder with a measured prefix and a CCZ final pair.
A switch chooses the highest outstanding phase bit. Recompute the prefix
ending TWO earlier, consume all lower debts and recursively pay any new
prefix ghosts. Test actual Kickmix fragments and certify all outcomes."""
from r2_env import *
import kickmix as km
sys.path.insert(0,str(LS))
from core import Tape,K,ONE,NW
class Builder:
    def __init__(self,A,T,cin,free,base=5000):
        self.A,self.T,self.cin,self.free=A,T,cin,list(free)
        self.L=len(T)-2;self.ops=[];self.next=base
    def add(self,g,*v,b=None):
        assert len(set(v))==len(v)
        self.ops.append((g,v,b))
    def xadd(self,a,t):
        if a==ONE:self.add('X',t)
        elif a!=None:self.add('CX',a,t)
    def hmr(self,t):
        b=self.next;self.next+=1
        self.add('HMR',t,b=b);return b
    def text(self):
        ans=[]
        for g,v,b in self.ops:
            s=' '.join([g]+['q'+str(z) for z in v])
            if b!=None:s+=(' b' if g=='HMR' else ' if b')+str(b)
            ans.append(s)
        return ans
    def basis(self,i,c,undo=False):
        a,b=self.A[i],self.T[i];assert type(a)==int
        if not undo:self.xadd(a,b)
        self.xadd(c,a)
        if undo:self.xadd(a,b)
    def sum(self,i,c):
        self.xadd(self.A[i],self.T[i]);self.xadd(c,self.T[i])
    def place(self,i,c,t):
        k=i-1
        self.basis(k,c)
        self.add('CCX',self.A[k],self.T[k],t)
        self.basis(k,c,True)
        self.xadd(c,t)
    def clear(self,i,c,t):
        k=i-1
        self.xadd(c,t)
        m=self.hmr(t)
        self.basis(k,c)
        self.add('CZ',self.A[k],self.T[k],b=m)
        self.basis(k,c,True)
    def pay(self,i,c,b=None):
        # phase of c_i, given c_(i-1); c_i = c XOR (a XOR c)(a XOR sum)
        k=i-1
        if c!=None:self.add('Z',c,b=b)
        self.basis(k,c)
        self.add('CZ',self.A[k],self.T[k],b=b)
        self.basis(k,c,True)
    def pay2(self,j,c):
        # phase of c_j, given c_(j-2); ordinary and repeated sign bits allowed
        i=j-2;v=self.T[i+1];b=self.A[i+1]
        self.pay(j,c)
        self.xadd(b,v);self.add('X',v)
        self.basis(i,c)
        self.add('CCZ',self.A[i],self.T[i],v)
        self.basis(i,c,True)
        self.add('X',v);self.xadd(b,v)
    def repair(self,G):
        # At most two live scratch. Highest active m_j wins, and after
        # that branch any subsequent lower-bit branches are inhibited.
        for j in sorted(G,reverse=True):
            self.add('PUSH_CONDITION',b=G[j])
            new={};c={0:self.cin};L=j-2
            for i in range(1,L+1):
                c[i]=self.free[(i-1)%2]
                self.place(i,c[i-1],c[i])
                if i in G:self.add('Z',c[i],b=G[i])
                if 2<=i<L:
                    if i==2:self.clear(1,c[0],c[1])
                    else:new[i-1]=self.hmr(c[i-1])
            if j-1 in G:self.pay(j-1,c[L],G[j-1])
            self.pay2(j,c[L])
            if L:self.clear(L,c[L-1],c[L])
            if L>=2:
                if L==2:self.clear(1,c[0],c[1])
                else:new[L-1]=self.hmr(c[L-1])
            if new:self.repair(new)
            for k in G:
                if k<j:self.add('BIT_STORE0',G[k])
            self.add('POP_CONDITION')
    def undo_add(self,debt):
        # Caller has supplied the complement frame. Restore all sum bits
        # and pay every incoming debt at the first placement of its carry.
        L=self.L;G={};c={0:self.cin}
        self.sum(0,c[0])
        for i in range(1,L+1):
            c[i]=self.free[(i-1)%2]
            self.place(i,c[i-1],c[i])
            if i in debt:self.add('Z',c[i],b=debt[i])
            self.sum(i,c[i])
            if 2<=i<L:
                if i==2:self.clear(1,c[0],c[1])
                else:G[i-1]=self.hmr(c[i-1])
        a,b=self.A[L],self.T[L];t=self.T[L+1]
        if a==ONE:
            self.add('X',c[L]);self.add('X',b);self.add('CCX',c[L],b,t)
            self.add('X',b);self.add('X',c[L])
        else:
            self.basis(L,c[L]);self.add('CCX',a,b,t);self.basis(L,c[L],True)
        self.sum(L+1,c[L])
        self.clear(L,c[L-1],c[L])
        G[L-1]=self.hmr(c[L-1])
        self.repair(G)
    def text_fix(self):
        return [s.replace('BIT_STORE0 q','BIT_STORE0 b') for s in self.text()]
def expect(L):
    R=[0,0]
    for j in range(2,L):R.append((R[j-1]+j-1+R[max(j-3,0)])/2)
    return L+1+R[L-1]
def conditional_program(t):
    # Decode scratch-repair branches into a bit-packed state tree,
    # stopping a branch at every live, random PUSH guard.
    def parse0(s):
        if s.startswith('BIT_STORE0 '):return ('BIT_STORE0',(wire(s.split()[1]),),None)
        return parse(s)
    ops=list(map(parse0,t))
    control={b for g,d,b in ops if g=='PUSH_CONDITION'}
    end={};stack=[]
    for i,(g,d,b) in enumerate(ops):
        if g=='PUSH_CONDITION':stack.append(i)
        if g=='POP_CONDITION':end[stack.pop()]=i
    assert not stack
    return ops,control,end
def verify(t,q,n):
    ops,control,end=conditional_program(t)
    orig=q[:];one=(1<<n)-1;stats=Counter()
    def traverse(i,q,flags,due,z,cc,h,depth):
        while i<len(ops):
            g,d,b=ops[i]
            if g=='PUSH_CONDITION':
                if not flags[b]:i=end[i]
            elif g=='POP_CONDITION':pass
            elif g=='BIT_STORE0':flags[d[0]]=0
            elif g=='HMR':
                x,m=d;u=q[x];q[x]=0;h+=1
                if m in control:
                    traverse(i+1,q[:],{**flags,m:1},due.copy(),z^u,cc,h,depth+1)
                    depth+=1;flags[m]=0
                else:due[m]=u
            elif g in ('Z','CZ','CCZ','NEG'):
                v=ph(g,d,q,one)
                if b is None:z^=v
                elif b in control:
                    if flags[b]:z^=v
                else:due[b]^=v
                if g=='CCZ':cc+=1
            else:
                assert b is None
                opdata(g,d,q,one)
                cc+=int(g in ('CCX','CSWAP'))
            i+=1
        assert q==orig and not z and not any(due.values()),(cc,h,z.bit_count(),[b for b,v in due.items() if v])
        stats['prob']+=2.**-depth
        stats['products']+=cc*2.**-depth
        stats['HMR']+=h*2.**-depth
        stats['leaves']+=1
        stats['max_depth']=max(stats['max_depth'],depth)
    traverse(0,q,{}, {},0,0,0,0)
    assert stats['prob']==1
    return stats
def test(L,sign_extended):
    n=L+2;bits=4 if sign_extended else n+1
    c=Tape(36);c.free=[n+bits+1,n+bits];c.live=34;c.tag('adder')
    A=list(range(n,n+bits))
    cin=None if sign_extended else A.pop()
    if sign_extended:A+=[A[-1]]*(n-len(A))
    T=list(range(n));free=c.free[:]
    debt=NW.fwd(c,A,T,cin)
    fw=K.kmx_text(c,list(range(22))).splitlines()[23:]
    inv=Builder(A,T,cin,free,base=c.nbits)
    for k in T:inv.add('X',k)
    inv.undo_add(debt)
    for k in T:inv.add('X',k)
    rv=inv.text_fix()
    count=1<<(n+bits)
    x=np.arange(count,dtype=I)
    q=words(x,n+bits)+[0,0]
    proof=verify(fw+rv,q,len(x))
    assert proof['products']==expect(L)+L+1
    f=km.Circuit('\n'.join(fw));r=km.Circuit('\n'.join(rv))
    operand=sx(x>>n,4) if sign_extended else (x>>n&((1<<n)-1))+(x>>(2*n))
    goal=(x>>n<<n)|((x+operand)&((1<<n)-1))
    paid=0
    for i in range(0,len(x),1024):
        s=km.Simulator(batch_size=1024,seed=i+28,counting_operations=True);s.clear_for_shot()
        for j in range(n+bits):s.write_across_shots(km.q(j),((x[i:i+1024]>>j)&1).astype(bool))
        for a,w in [(f,goal),(r,x)]:
            s.do(a)
            for j in range(n+bits+2):assert np.array_equal(s.read_across_shots(km.q(j)),(w[i:i+1024]>>j)&1)
        assert not s.read_phase_flipped_across_shots(out=int)
        paid+=s.operation_statistics().num_toffoli_like
    return dict(domain=count,stats=proof,expected_inverse=expect(L),native_draw=paid/count,
        static_reverse=r.operation_statistics().num_toffoli_like,HMR_reverse=sum(v.startswith('HMR') for v in rv),
        text_forward=fw,text_reverse=rv)
if __name__=='__main__':
    d={}
    for l in (5,9):
        d[l]=test(l,l==9)
        print(l,{k:v for k,v in d[l].items() if not k.startswith('text')},flush=True)
    report('roll',d,[LS/'vendor/invsqrt_fc_narrow.py'])
