# SPDX-License-Identifier: Apache-2.0
"""A principal-unit inverse by retaining the common odd/even quotient.
The middle contribution uses a transposed multiplication on disjoint words.
The data path has no clean ancilla, measurements, or phase-dependent branches.
"""
from principal import *
from first_column import table,hold,powrow,axpy
from functools import cache

@cache
def tri_cost(n,twist=False):
    if n<=1:return 0
    return len(middle_plan(n,n//2,twist))+tri_cost(n//2,twist)+tri_cost(n-n//2,twist)

@cache
def pricing(n):
    p=sum(b['expected_T'] for b in ledger(n).values())
    if n<=2:return 0,'power'
    e,o=(n+1)//2,n//2
    q=99*(2*tri_cost(o)+tri_cost(e-1,True))+pricing(e)[0]
    return min((p,'power'),(q,'ratio'))

def pair_hold(s,row,coeff):
    a,f=hold(s,[w[:12] for w in row],coeff)
    b,h=hold(s,[w[12:] for w in row],coeff)
    def end():h();f()
    return a+b,end

@cache
def middle_plan(n,k,twist):
    # z_l=sum_i c_(k-1+l-i)*x_i
    # Pair z against y: <z,y>=<c,rev(x)*y>.
    plan=[]
    check=np.zeros((n-k,k,n-1),np.int32)
    for a,col in enumerate(table(n-1)):
        lo=powrow(a,k)[::-1]
        hi=powrow(a,n-k)
        for l,v in enumerate(hi):
            for i,u in enumerate(lo):
                check[l,i]^=m.mul(m.mul(v,u),np.array(col,np.int32))
        if twist:
            col=[int(m.j.ref.sqrt_table[v]) for v in col[::2]]
            if not any(col):continue
        plan.append((tuple(col),tuple(lo),tuple(hi)))
    for l in range(n-k):
        for i in range(k):
            check[l,i,k-1+l-i]^=1
    assert not check.any()
    return plan

def cross(s,c,x,y,twist):
    n=len(x)+len(y)
    net=masks(2)[0] if twist else tensor()
    for col,u,v in middle_plan(n,len(x),twist):
        a,end_a=pair_hold(s,c[:n-1],col)
        b,end_b=pair_hold(s,x,u)
        assert v[0]==1
        def scatter():
            for reg,w in zip(y[1:],v[1:]):
                if w:
                    axpy(s,y[0][:12],reg[:12],w)
                    axpy(s,y[0][12:],reg[12:],w)
        scatter()
        s.emit_bipartite(a,b,y[0],net)
        scatter();end_b();end_a()

def tri(s,c,x,back=False,twist=False):
    # x <- x*(1+s*c) mod s^n. c never overlaps x. For twist,
    # use the polynomial square, including the zero odd positions.
    n=len(x)
    if n<=1:return
    k=n//2
    a,b=x[:k],x[k:]
    tri(s,c,a if back else b,back,twist)
    cross(s,c,a,b,twist)
    tri(s,c,b if back else a,back,twist)

def inverse(s,w,back=False):
    n=len(w)
    if pricing(n)[1]=='power':
        for p in ((16,4,2) if back else (2,4,16)):
            if p<n:layer(s,w,p,back)
        return
    E=w[::2];O=w[1::2]
    # w[0] holds a spectator scalar. The formal constant is always 1.
    tri(s,E[1:],O,True)
    if back:inverse(s,E,True)
    if not back:tri(s,O,E[1:],False,True)
    for r,z in zip(O,E[1::2]):s.xor_linear_cols(r,z,columns(2))
    if back:tri(s,O,E[1:],True,True)
    else:inverse(s,E,False)
    tri(s,E[1:],O,False)

def test_ratio(x,y):
    n=len(x);s=g.ExactGateSim(pack(x.T),n,0,840)
    before=s.v.copy()
    wires=[list(range(12*i,12*(i+1))) for i in range(70)]
    words=[wires[i]+wires[i+1] for i in range(6,70,2)]
    inverse(s,words)
    gate_equal(s,wires,y.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    ph=ag.phase_probe(s,840);after=s.ops.copy()
    inverse(s,words,True)
    rec=ag.measurement(s,before,ph,ops,mid,n,a,s.t_count()-a,after)
    assert rec['peak_Q']==840 and rec['sign_lane_pairs']==0
    assert a==rec['return_T']==pricing(32)[0]
    rec.update(input_sha=m.digest(x.T),output_sha=m.digest(y.T))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],flush=True)
    return rec

def main():
    q='--fast' in sys.argv
    x,y=fixture(q)
    print('VERIFIED powers versus common quotient',[(n,pricing(n)) for n in range(4,33,4)],flush=True)
    result=test_ratio(x,y)
    if q:return
    base=read(ROOT/'receipts'/'principal.json')['VERIFIED']['physical']
    for k in ('rows','input_sha','output_sha','peak_Q'):assert result[k]==base[k]
    drop=2*(base['forward_T']-result['forward_T'])
    assert drop>0
    ls={n:pricing(n) for n in range(32,0,-4)}
    finish('ratio',dict(physical=result,comparison_to_principal_T=drop,
        scope='Isolated inversion of positive coefficients of a length-32 principal unit, same data as principal.py.'),
        dict(build=False,new_score=None,net_saving=None,exact_Q=None,exact_T=None,
          regular_profiles=ls,eight_regular_blocks_both_T=2*sum(x[0] for x in ls.values()),
          missing=['all frame changes and zero controls','actual raw-to-tape gate synthesis','routing and global score']))
if __name__=='__main__':main()
