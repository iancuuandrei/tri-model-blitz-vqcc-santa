# SPDX-License-Identifier: Apache-2.0
from emit import *
def transformed(k,A,truth):
    # q3 <- q3 XOR truth(q0,q1,q2), constant term 0. Carriers unchanged.
    idx=np.arange(A)
    pi=idx^(((truth>>(idx%8))&1)<<3)
    assert np.array_equal(pi[pi],idx)
    return lib.dbits(target_words(k,A)[pi])
def tensor(d):
    G=d[:len(d)//8*8].reshape(-1,8,30)
    v=(G^G[:,:1]^G[:1]^G[0,0])[1:,1:].reshape(-1,210)
    return [pack(r) for r in v]
def try_shear(k=1,truth=0x80):
    d=transformed(k,1473,truth)
    print('rank',rank(tensor(d)),flush=True)
    bas=base(k,1473,3)
    fn=Path(f'shear_planes_{k}_{truth}.json')
    if fn.exists():
        p,dt=json.loads(fn.read_text())
    else:
        p,dt=lead.solve_m8_paired_planes(d,[],[18,16],seed=155,n_threads=1,beam=48,restarts=3)
        save(fn,[p,dt])
    print('planes',len(p),dt,flush=True)
    n=len(p)-84
    # n lock pairs must release at least one direction before the next allocation.
    q=Path('artifacts/nonlinear_B1_128.json')
    replay=json.loads(q.read_text())['model'] if q.exists() else None
    if replay:
        lib.HOPS.update({(replay['seed'],int(d0)):i for d0,i in replay['locks'].items()})
    for seed in ([replay['seed']] if replay else range(155,162)):
        p1=lib.order_pairs(p,len(bas),[lib.projected(v,184) for v in bas.values()],n,seed)
        try:
            events,st=lib.b1cache(p1,bas,d,k,seed,92,n,True)
            break
        except (ValueError,AssertionError) as e:
            print('retry',seed,e,flush=True)
    else:raise ArithmeticError('prefix')
    ops,s=lib.emit38(k,d,bas,events,st)
    # The low wires are built after the high-only CX fanouts of the free input bits.
    # Move these fanouts after the shear; q3 is changed only while low products exist.
    before=next(i for i,t in enumerate(ops) if t[0]=='CCX')
    after=[i for i,t in enumerate(ops) if t[0]=='CCX'][3]+1
    first_clear=next(i for i,t in enumerate(ops) if t[0]=='HMR' and t[1]==49)
    wires=[None,0,1,46,2,47,48,49]
    shear=[('CX',wires[i],3) for i in each(lib.anf(truth,3))]
    # Potential CX from low monomials to output during construction never controls a carrier.
    gates=ops[:5]+ops[before:after]+shear+ops[5:before]+ops[after:first_clear]+shear[::-1]+ops[first_clear:]
    s.update(truth=truth,anf=lib.anf(truth,3),seed=seed,dt=dt)
    check(f'nonlinear_B{k}_{truth}',gates,k,1473,s)
if __name__=='__main__':try_shear()


