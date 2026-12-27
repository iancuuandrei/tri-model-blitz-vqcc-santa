"""Asymmetric C=2 carry lift. Real kickmix fragment, all k,h,dirty states.
H = unsigned 9-bit word, K a 2-bit carry. H+=K, reach a cut with both
scratch wires free, H-=K and pay each measurement debt from the two
values of the bit just toggled. No serialized circuits."""
from lift import *
def gen(mixed):
    ops=[];num=0
    def add(g,*qs,b=None):
        ops.append(' '.join([g]+['q'+str(q) for q in qs])+(' if b'+str(b) if b!=None else ''))
    def erase(t):
        nonlocal num
        n=num;num+=1;ops.append(f'HMR q{t} b{n}')
        return n
    def xor(a,b):
        if a!=None:add('CX',a,b)
    def maj(a,u,v,t):
        # a = incoming carry, u = K bit (possibly zero), v = H bit
        if a is None:add('CCX',u,v,t);return
        if u is None:add('CCX',a,v,t);return
        xor(a,u);xor(a,v);add('CCX',u,v,t);xor(a,u);xor(a,v);xor(a,t)
    c=None;debt={}
    for i in range(8):
        t=11+i%2;u=9+i if i<2 else None
        maj(c,u,i,t)
        xor(u,i);xor(c,i)
        if c!=None:debt[i]=erase(c)
        c=t
    xor(c,8);debt[8]=erase(c)
    end=len(ops)
    for i in range(9):add('X',i)
    # Recover c2 from complemented output with two clean wires,
    # HMR c1. Register c2 remains the increment control.
    maj(None,9,0,11);maj(11,10,1,12)
    add('CZ',9,0,b=erase(11))
    for i in range(8,1,-1):
        a=[]
        if mixed:dirty([12]+list(range(2,i)),i,11,list(range(13,17)),a)
        else:kg([12]+list(range(2,i)),i,11,a)
        add('Z',i,b=debt[i])
        for g,*q in a:
            if g=='erase':add('CZ',*q[:2],b=erase(q[2]))
            else:add(g,*q)
        add('Z',i,b=debt[i])
    # c2=K1*~H1 + c1*(K1 XOR ~H1) over GF(2)
    b2=erase(12)
    add('CZ',10,1,b=b2)
    xor(10,1);add('CCZ',9,0,1,b=b2);xor(10,1)
    add('Z',1,b=debt[1]);add('CCX',9,0,1);add('Z',1,b=debt[1])
    xor(10,1);xor(9,0)
    for i in range(9):add('X',i)
    return ops[:end],ops[end:]
def test(mixed):
    f,b=gen(mixed)
    a=km.Circuit('\n'.join(f))
    c=km.Circuit('\n'.join(b))
    y=np.arange(1<<15)
    x=(y&2047)|((y>>11)<<13)
    expected=(x&~511)|((x+(x>>9&3))&511)
    s=km.Simulator(batch_size=len(x),seed=191,counting_operations=True);s.clear_for_shot()
    for i in range(17):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
    for gate,goal in ((a,expected),(c,x)):
        s.do(gate)
        for i in range(17):assert np.array_equal(s.read_across_shots(km.q(i)),(goal>>i)&1),i
    assert s.read_phase_flipped_across_shots(out=int)==0
    t=a.operation_statistics().num_toffoli_like
    u=c.operation_statistics().num_toffoli_like
    assert sum('CCZ' in op for op in b)==1
    return dict(front=t,undo=u-.5,round_trip=t+u-.5,HMR=sum(op.startswith('HMR') for op in f+b),
                clean=2,dirty=4 if mixed else 0,simulated=len(x),mismatches=0,
                draw=s.operation_statistics().num_toffoli_like/len(x),forward=f,reverse=b)
if __name__=='__main__':
    data={name:test(b) for b,name in enumerate(['kg','dirty'])}
    for v in data.values():print({k:u for k,u in v.items() if not isinstance(u,list)})
    dump('asymmetric',data,[HERE/'lift.py'])
