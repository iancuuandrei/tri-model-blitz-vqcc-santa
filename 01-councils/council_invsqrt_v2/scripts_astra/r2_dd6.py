"""C2 zero-extended 9-bit DD6 lift, compatible with Round 1 forward."""
from r2_roll import *
import asymmetric
class Zero(Builder):
    def place(self,i,c,t):
        if i<=2:return super().place(i,c,t)
        self.add('CCX',c,self.T[i-1],t)
        self.add('CX',c,t)
    def clear(self,i,c,t):
        if i<=2:return super().clear(i,c,t)
        self.add('CX',c,t)
        self.add('CZ',c,self.T[i-1],b=self.hmr(t))
    def pay(self,i,c,b=None):
        if i<=2:return super().pay(i,c,b)
        self.add('Z',c,b=b)
        self.add('CZ',c,self.T[i-1],b=b)
    def pay2(self,j,c):
        if j==2:return super().pay2(j,c)
        i=j-2;v=self.T[i+1]
        self.pay(j,c)
        self.add('X',v)
        if i==1:
            self.basis(i,c)
            self.add('CCZ',self.A[i],self.T[i],v)
            self.basis(i,c,True)
        else:self.add('CCZ',c,self.T[i],v)
        self.add('X',v)
    def undo_zero(self):
        G={};c={0:None};L=7
        self.sum(0,None)
        for i in range(1,L+1):
            c[i]=self.free[(i-1)%2]
            self.place(i,c[i-1],c[i])
            self.add('Z',c[i],b=i-1)
            self.sum(i,c[i])
            if 2<=i<L:
                if i==2:self.clear(1,c[0],c[1])
                else:G[i-1]=self.hmr(c[i-1])
        self.add('CX',c[L],self.T[L+1])
        self.add('CCX',c[L],self.T[L],self.T[L+1])
        # c8 = c7 AND (original complemented digit 7).
        self.add('Z',c[L],b=7)
        self.add('CZ',c[L],self.T[L],b=7)
        self.clear(L,c[L-1],c[L])
        G[L-1]=self.hmr(c[L-1])
        self.repair(G)
def testzero():
    f,_=asymmetric.gen(False)
    b=Zero([9,10]+[None]*7,list(range(9)),None,[11,12],base=8)
    for j in range(9):b.add('X',j)
    b.undo_zero()
    for j in range(9):b.add('X',j)
    rv=b.text_fix()
    x=np.arange(2048,dtype=I)
    proof=verify(f+rv,words(x,11)+[0,0],len(x))
    assert proof['products']==8+expect(7)
    a=km.Circuit('\n'.join(f))
    c=km.Circuit('\n'.join(rv))
    y=np.arange(1<<15)
    x=(y&2047)|((y>>11)<<13)
    expected=(x&~511)|((x+(x>>9&3))&511)
    s=km.Simulator(batch_size=len(x),seed=191,counting_operations=True);s.clear_for_shot()
    for i in range(17):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
    for gate,goal in ((a,expected),(c,x)):
        s.do(gate)
        for i in range(17):assert np.array_equal(s.read_across_shots(km.q(i)),(goal>>i)&1),i
    assert s.read_phase_flipped_across_shots(out=int)==0
    data=dict(verified=proof,front=8,undo=expect(7),RT=proof['products'],clean=2,used=13,
              available_dirty_unused=4,static_reverse=c.operation_statistics().num_toffoli_like,
              HMR_static=sum(v.startswith('HMR') for v in f+rv),all_inputs=len(x),
              native_draw=s.operation_statistics().num_toffoli_like/len(x))
    print(data)
    report('dd6',dict(data,reverse=rv,forward=f),[HERE/'asymmetric.py',HERE/'r2_roll.py'])
if __name__=='__main__':testzero()
