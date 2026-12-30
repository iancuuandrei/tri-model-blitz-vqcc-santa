# SPDX-License-Identifier: Apache-2.0
"""Check all address counts, numerical interfaces, sign failure and pure gauges."""
from lab import *
import cp_solver as cp
import v8_cp_plugin as omega
import m32_cp_compiler as wire
import gzip
def tests():
    observed=[]
    rng=np.random.default_rng(1168)
    q,e,w,o=inputs(BASE[42])
    for A in (1473,1346,1219):
        charts,err=omega.gauge_check(q[:A],e,dm.reconstruct_u_vectors)
        z=charts[32]
        H=rng.uniform(.00001,.001,z.shape)
        for method in ('full30','full35'):
            proposal=omega.fit_suffix(z,H,locks=1,ccx=149,method=method,passes=1)
            y=proposal['words']
            plans=proposal['plans']
            pr=omega.compile_suffix(y,plans)[0]
            prev=list(map(wire.packed,y[:,-10:-5]));post=list(map(wire.packed,y[:,-5:]))
            compact=wire.prove(wire.compact_cp(prev,post,plans[0]),prev,post)
            assert compact['ccx']<=pr['ccx']<=149
            if method=='full30':
                bad=prev.copy();bad[-1]^=1<<6
                try:wire.compile_cp(bad,post,plans[0])
                except ValueError as ex:assert 'invariant' in str(ex)
                else:raise AssertionError('unsafe borrowed sign accepted')
            else:
                # The ungauged circuit implements a true XOR oracle.
                arbitrary=[int(v) for v in rng.integers(0,1<<35,A)]
                expected=[a^b^c for a,b,c in zip(prev,post,arbitrary)]
                wire.replay(wire.compile_cp(prev,post,plans[0]),arbitrary,expected)
            observed.append(dict(A=A,method=method,proof=pr,compact=compact,gauge_error=err))
    # Refit a fresh row with the saved benchmark policy and tie it to the CSV.
    H=cp.stiffness(q,e,w,o,dm,np.load('h0.npy'))
    z,t,v,b,h,a=cp.prepare_layout(q,e,w,o,H,1,32,dm)
    y,plans,proxy=cp.project(z,h,1,'full30',183)
    r=read('rows/42_1_full30_183.json')
    assert digest(y)==r['table_sha256'] and abs(proxy-r['H'])<1e-12
    pr=omega.compile_suffix(y,plans)
    assert pr[0]['kmx_sha256']==read('proofs/42_1_full30_183.json')['rows'][0]['kmx_sha256']
    save('operator_checks.json',dict(tests=observed,refit_hash=digest(y),peak_bytes=rss(),pid=os.getpid()))
    print('operator tests',len(observed),rss())
if __name__=='__main__':tests()
