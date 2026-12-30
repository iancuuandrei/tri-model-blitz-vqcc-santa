# SPDX-License-Identifier: Apache-2.0
from run161 import *
import v10_hybrid_compile_v159 as h
import priority66_153 as p
import time
print(limit.check())
words,_,_=h.load_candidate_input(source)
for k,floor in [(6,237),(8,201)]:
    x,y=pair(words,k)
    best=json.loads(Path(f'build/159/b{k}.json').read_text())['meta']['ccx']
    for seed in range(1611,1623):
        t=time.monotonic()
        try:
            raw,m,mode=p.compile_priority66_153(x,y,seed=seed,n_axes_b555=36000,n_gl11_hb=2,n_gl11_p66=128,max_ccz=0)
        except AssertionError as ex:
            print('skip',str(ex));continue
        print(k,seed,m['ccx'],m['ccz_if'],m['plan_name'],m['evictions'],time.monotonic()-t,limit.check())
        if m['ccz_if'] or m['ccx']>=best:continue
        r=h.verify_single_kmb(raw,x,y,mode=mode,salt=f'161-retune-{seed}',repeats=16)
        assert r['verified'] and r['mutations_rejected']>=11 and r['qubits']<=128 and r['z_pow']==0
        assert r['shots_per_addr_per_dir']==64 and not any(r[key+'_errors'] for key in ['word','phase','selection','scratch'])
        out=Path('build')/f'tune{seed}'
        out.mkdir(exist_ok=True)
        (out/f'angle_k_{k}.kmb').write_bytes(raw)
        g.safe_dump_json(out/f'b{k}.json',dict(k=k,deep=False,seed=seed,mode=mode,meta=m,verify=r,elapsed_s=time.monotonic()-t,limits=limit.check(),sha256=g.sha256_bytes(raw)))
        best=m['ccx']
        if best<=floor:break
