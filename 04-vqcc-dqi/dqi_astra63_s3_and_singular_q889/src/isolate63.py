# SPDX-License-Identifier: Apache-2.0
"""Isolated second head and first failure tracing."""
from diagnose63 import *
import inspect,random
def experiment(slot,P,N,D,flags,target,ripple=True):
    env=dict(vars(v),slot=slot,apply=ripple)
    ss=inspect.getsource(v.native_return)
    ss=ss.replace("st = [];",'''block=apply and fl3[1] and P[slot+1]==Z
    if block:D1=M.padd(D1,[P[slot][0],0,P[slot][1]])
    st = [];''')
    ss=ss.replace('exact_state = ','''pre=[H[i] for i in range(33)]+[tuple(N),tuple(D)]
    if block:
        assert H[slot]==Z
        H[slot]=M.kadd((D[0]^D[1],D[2]^M.mul(2048,D[1])),H[slot+2])
        H[slot+2]=tuple(P[slot])
        D=M.padd(D,[P[slot][0],0,P[slot][1]])
    exact_state = ''')
    ss=ss.replace("range(31, 16, -2)","range(31,14,-2)")
    ss=ss[:ss.index('    ok = ')]+'    return [i for i in range(33) if pre[i]!=P[i]], [i for i in range(33) if heads[i]!=P[i]], exact_state, pre[33:], heads[33]\n'
    exec(ss,env)
    return env['native_return'](P,N,D,flags)
def profile():
  rng=random.Random(631)
  for t in (17,18,19,21,31,32,33,34,35):
    err,lam,om=v.make(rng,t)
    g,y,a,bb=v.data8(M.syndromes(err))
    try:p,f,c=v.extractor_old(y)
    except M.DomainFailure as e: print(t,e); continue
    A=v.pass_e(p,a[0],1,v.e_init(1,a[0],a[1],True),True)
    B=v.pass_e(p,bb[0],1,v.e_init(1,bb[0],bb[1],False),False)
    N,D,flags,P33,P34=v.end_block(A,B); v._true_P33[0]=P33
    for j in (None,18,22):
        P=p[:]
        if j:P[j]=Z
        print(t,j,experiment(17,P,N,D,flags,None,True),experiment(17,P,N,D,flags,None,False))
if __name__=='__main__':profile()
