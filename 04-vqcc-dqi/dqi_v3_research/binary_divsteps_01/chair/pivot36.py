# SPDX-License-Identifier: Apache-2.0
"""R36c pivot diagnosis on the actual failing row. Polynomial and jet
identities only. No assumption of an available reversible control."""
from cases36 import *
import inspect
from isolation63 import solve
v=d.v
M=d.M
zero=(0,0)
def replace_once(s,find,new):
    assert s.count(find)==1,find
    return s.replace(find,new)
def branch_extract():
    # The surviving square-root Wronskian is invariant under exchange.
    s=inspect.getsource(v.extractor_old)
    start='            PA, PB = P[2 * b - 1], P[2 * b]'
    s=replace_once(s,start,start+'\n            if flags.get(2*b-1,False): n,d=d,n')
    s=replace_once(s,'            e = M.kscale(e, ki)','            e = M.kscale(e, ki)\n            if flags.get(2*b-1,False): n,d=d,n')
    env=dict(vars(v))
    exec(compile(s,'<S1 transpose test>','exec'),env)
    return env['extractor_old']
def branch_end():
    s=inspect.getsource(v.pass_e)
    s=replace_once(s,'def pass_e(P,','def pass_e(P,flags,')
    s=replace_once(s,'        c0, c1 = P[k]', '''        c0, c1 = P[k]
        if at_zero and flags.get(k,False):n,d=d,n
        if not at_zero and not k%2 and flags.get(k-1,False):c0,c1=0,0''')
    s=replace_once(s,'    return n, d, e','        if at_zero and not k%2 and flags.get(k-1,False):n,d=d,n\n    return n, d, e')
    env=dict(vars(v))
    exec(compile(s,'<terminal transpose test>','exec'),env)
    return env['pass_e']
ex=branch_extract();end=branch_end()
def plus(x,y):return M.trim(M.padd(x,y))
def times(x,y):return M.trim(M.pmul(x,y))
def div(x,q):
    u,r=M.pdivmod(x,q);assert not M.trim(r)
    return M.trim(u)
def ordinary(N,D,P,k):
    q=v.C.q(v.SLOT_NODE[k])
    return M.trim(D),plus(times(q,N),times(P[k],D))
def backward(P,h,N,D):
    # S2 generation from the terminal words.
    N,D=M.trim(N),M.trim(D)
    for k in range(32,0,-2):
        if h.get(k-1,False):
            q=v.C.q(v.SLOT_NODE[k])
            assert tuple(P[k-1])==zero
            N,D=times(q,N),plus(times(q,D),times(P[k],N))
        else:
            N,D=ordinary(*ordinary(N,D,P,k),P,k-1)
        assert len(N)<=35-(k-1) and len(D)<=36-(k-1)
    return ordinary(N,D,P,0)
def path(N,D,h):
    def ratio(U,V,a):
        x=M.pevalK(U,M.alpha(a));y=M.pevalK(V,M.alpha(a))
        return M.head_coeffs(M.kmul(x,M.kinv0(y)),a)
    current=[];zeros=[];k=0
    while k<33:
        a=v.SLOT_NODE[k];q=v.C.q(a)
        if h.get(k,False):
            assert M.pevalK(N,M.alpha(a))==zero
            first=div(N,q)
            if M.pevalK(first,M.alpha(a))==zero:zeros.append(k)
            H=ratio(D,first,a)
            N,D=first,div(plus(D,times(first,H)),q)
            current+= [zero,H];k+=2
        else:
            if M.pevalK(N,M.alpha(a))==zero:zeros.append(k)
            H=ratio(D,N,a)
            N,D=div(plus(D,times(N,H)),q),N
            current.append(H);k+=1
    return current,N,D,zeros
def run(r,keep=True):
    S=r['shifted'];L=solve(S,r['weight'])
    G,Y,g,f=v.data8([None]+S)
    O=M.trim(M.pmod(M.pmul(G,L),v.U))
    P,h,_=ex(Y)
    odd=[j for j in h if h[j]]
    old=v.extractor_old(Y)[0]
    A=end(P,h,g[0],1,v.e_init(1,g[0],g[1],True),True)
    B=end(P,h,f[0],1,v.e_init(1,f[0],f[1],False),False)
    N,D,flags,_,_=v.end_block(A,B)
    Nf,Df=backward(P,h,N,D)
    H,Nr,Dr,z=path(Nf,Df,h)
    reduced=[k for k in range(33) if H[k]!=P[k]]
    ok=not plus(times(O,Df),times(L,Nf))
    def compare(N,D):return not plus(times(O,D),times(L,N))
    if keep:
        assert ok
        assert M.trim(N)==Nr and M.trim(D)==Dr and not reduced
        assert len(v.C.pgcd(Df,v.C.deriv(Df)))==1
        assert not M.trim(M.pmod(Df,L))
        assert not plus(times(Nf,L),times(Df,O))
        x,y=v.synth(P,N,D)
        o=d.trace(r,c.places())
        x0,y0=backward(old,h,o['N'],o['D'])
        raw,_,_,_=path(O,L,h)
        assert raw==P
        rec=dict(changed_future_heads=[i for i in range(33)if P[i]!=old[i]],
            flags=odd,terminal_flags=flags,original_ratio=compare(o['Nf'],o['Df']),
            only_synthesis=compare(x0,y0),only_prefix_and_terminal=compare(x,y),
            full_ratio=ok,restored_heads=len(P)-len(reduced),native_seed_restored=N==Nr and D==Dr,
            D_degree=len(Df)-1,padding_factor=div(Df,L),Q_den_zero=z,conversion=d.loc(Df,c.places())[0],
            H=[P[i+1]for i in odd],zero_probes=[P[i]for i in odd],sample_hash=r['syndrome_sha256'])
        return rec
    return ok,not reduced,N==Nr and D==Dr,odd
if __name__=='__main__':
    r,=read(ROOT/'tmp/diagnose-e1dee6e5f471-engine-1.json')
    q=run(r['sample'])
    print('VERIFIED',q)
    save('pivot36',q,scope='Counterfactual on a diagnosed row. Arithmetic identities before a gate implementation. T, HMR, width and correction for a second degenerate site remain open.')
