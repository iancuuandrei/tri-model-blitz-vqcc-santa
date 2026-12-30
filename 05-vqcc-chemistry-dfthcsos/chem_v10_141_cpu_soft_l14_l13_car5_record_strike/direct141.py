# SPDX-License-Identifier: Apache-2.0
"""Control for the trained-code beam. Use the original #140 balanced
projection, freeze the endpoint shared with the locked neighbour."""
from upgrade141 import *
def original():
    wave.start=time.monotonic();wave.inp=rawinit();wave.jfile='direct.json'
    rows=json.loads(Path(wave.jfile).read_text()) if Path(wave.jfile).exists() else []
    t=load(cases['134'])
    gh=f.compute_exact_gh_cpu(*t)
    Z=probe(t)
    for k in [4,5,7,8]:
        for L in [14,13]:
            name=f'134_dp_B{k}_m20_L{L}'
            if any(r['name']==name for r in rows):continue
            pp=proj(t,k,20,L,[v for v in locks if v!=k],gh,False)
            protect(t[0],pp[0],k,locks)
            st=f.verify_structure(pp[0],locks)
            assert st[f'B{k}']['m']==20 and st[f'B{k}']['L']==L
            direct=f.eval_exact_lowmem(*pp)
            lb=bound(pp,Z)
            print('projected',name,direct,'lower',lb,flush=True)
            data=dict(locked=locks,parent='134',attempt=[k,20,L],structure=st,projected=direct,span_lb_mHa=lb)
            if lb>20.01:
                assert not log(name,pp,rows,dict(**data,kind='span-screen'))
                continue
            tt,info=refit(pp,locks)
            protect(t[0],tt[0],k,locks)
            log(name,tt,rows,dict(**data,kind='balanced',**info))
if __name__=='__main__':original()
