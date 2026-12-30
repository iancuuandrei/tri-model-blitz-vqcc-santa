# SPDX-License-Identifier: Apache-2.0
"""Counterfactual word-level propagation through the complete 70-moment map.
Uses the version-pinned independent R30 recurrence and its exact checker."""
from routes36 import P,np,inspect,LAB,ROOT,read,save,sys
from archive36 import sha
from collections import Counter
import coordinate36
def modified():
    s=inspect.getsource(P.run_76_batch)
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('    tail_swaps = 0','''    tail_swaps = 0
    transpose={}
    traces=[]
    def exchange(n,d,control):
        return tuple(np.where(control,b,a) for a,b in zip(n,d)),tuple(np.where(control,a,b) for a,b in zip(n,d))''')
    sub('            kp = kap[b] ^ kap[a]','''            bit=transpose[2*b-1]
            n,d=exchange(n,d,bit)
            kp = kap[b] ^ kap[a]''')
    sub('            e = kscale(e, ki)','''            e = kscale(e, ki)
            n,d=exchange(n,d,bit)''')
    sub('        n_zero = (n[0] == 0) & (n[1] == 0)','''        n_zero = (n[0] == 0) & (n[1] == 0)
        transpose[s] = n_zero.copy()''')
    sub('        pb_val = ksq(kinv0(x))','''        traces.append((s,n_zero.copy(), ~x_zero))
        pb_val = ksq(kinv0(x))''')
    sub('            e_ ^= mul(mult, n_)','''            if k and at_zero and k%2:
                bit=transpose[k]
                n_,d_=np.where(bit,d_,n_),np.where(bit,n_,d_)
            if k and not at_zero and k%2==0:
                bit=transpose[k-1]
                mult=np.where(bit,0,mult)
                h=np.where(bit,0,h)
            e_ ^= mul(mult, n_)''')
    sub('            d_, n_ = n_, n_new','''            d_, n_ = n_, n_new
            if k and at_zero and k%2==0:
                bit=transpose[k-1]
                n_,d_=np.where(bit,d_,n_),np.where(bit,n_,d_)''')
    sub('        newD = np.zeros((degD + 2, B), dtype=I32)','''        if s_idx and not s_idx%2:
            tag=transpose[s_idx-1]
            if np.any(tag):
                dd=degD
                u=N_cur[:dd,tag];w=D_cur[:dd+1,tag]
                nu=np.zeros((dd+2,len(u[0])),dtype=I32)
                dw=np.zeros((dd+3,len(u[0])),dtype=I32)
                for dest,term in ((nu,u),(dw,w)):
                    dest[2:]^=term
                    dest[1:-1]^=term
                    dest[:-2]^=mul(kk,term)
                dw[:dd]^=mul(c0[tag],u)
                dw[1:dd+1]^=mul(c1[tag],u)
        newD = np.zeros((degD + 2, B), dtype=I32)''')
    sub('        degD += 1','''        degD += 1
        if s_idx%2 and np.any(tag):
            N_cur[:dd+2,tag]=nu
            D_cur[:dd+3,tag]=dw''')
    sub('    return fail_reason, D_out, N_out, P[0], dict(', '    return fail_reason, D_out, N_out, traces, dict(')
    scope=dict(vars(P))
    exec(compile(s,'<transpose-70>','exec'),scope)
    return scope['run_76_batch']
def verify():
    f=modified();small='--fast' in sys.argv
    path=LAB/'free_width_arch_06/tmp/tape.npy'
    tape=np.load(path,mmap_mode='r',allow_pickle=False)
    t=P.build_76_tables()
    u=t['U']
    x=read(ROOT/'tmp/diagnose-e1dee6e5f471-engine-1.json')[0]['sample']
    y=read(ROOT/'tmp/diagnose-008850d0c956-engine-4.json')[-1]['sample']
    assert (x['batch'],x['lane'])==(198,29) and (y['batch'],y['lane'])==(396,146)
    witness=np.array([r['shifted']for r in (x,y)],dtype=np.int32)
    tr=np.array([coordinate36.phi(i,9)for i in range(4096)],dtype=np.int32)
    result={};step=2048
    for name,data in [('detected',witness),('control',tape[102400:102414,:70]),('directed',tape[102414:,:70]),('weighted',tape[:(2048 if small else 102400),:70])]:
        cases=Counter();before=Counter();after=Counter();rows=Counter()
        for start in range(0,len(data),step):
            S=data[start:start+step].T.astype(np.int32)
            if name=='weighted':S=tr[S]
            init,D0,N0,_,_=P.run_76_batch(S)
            fail,D,N,events,_=f(S,first_test=1)
            before.update(x for x in init if x)
            after.update(x for x in fail if x)
            ok=np.array([not x for x in fail]);old=np.array([not x for x in init])
            mod=np.zeros(len(ok),dtype=bool)
            for s,z,nonzero in events:
                b=z&nonzero
                if b.any():cases[s]+=int(b.sum())
                mod |= b
            outside=(~mod)&old
            assert np.array_equal(D[:,outside],D0[:,outside]) and np.array_equal(N[:,outside],N0[:,outside])
            count=lambda a:int(np.count_nonzero(a))
            rows.update(total=len(old),old_ok=count(old),new_ok=count(ok),nontrivial=count(mod),unchanged_regular=count(outside))
            rows['new_identity_errors']+=P.verify_congruence_batch(S[:,ok],D[:,ok],N[:,ok],u) if ok.any() else 0
            if (mod&old).any():
                for j in np.flatnonzero(mod&old):
                    rows['old_counterexamples']+=int(bool(P.verify_congruence_batch(S[:,j:j+1],D0[:,j:j+1],N0[:,j:j+1],u)))
        result[name]=dict(**rows,sites=dict(cases),before=dict(before),after=dict(after))
        print('VERIFIED',name,result[name],flush=True)
    return dict(groups=result,source_sha256=sha(LAB/'free_width_arch_30/neon_bridge/check.py'),tester=sha(Path(__file__)))
from pathlib import Path
if __name__=='__main__':
    data=verify()
    save('transpose36',data,scope='Word identities only. Admission to a completed 35-degree pair and exact polynomial tests. No reversible schedule, no phase checks or qualifying full circuit.')
