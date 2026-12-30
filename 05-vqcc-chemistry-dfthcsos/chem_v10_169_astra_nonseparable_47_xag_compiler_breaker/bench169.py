# SPDX-License-Identifier: Apache-2.0
from common import *
from d4a_fb2_exempt import make_pure_l15_pair,make_car5_quad_rows
def bench(name,x,y,out):
    raw,meta,mode=out[:3]
    v=verify_single_kmb(raw,x,y,mode=mode,salt=name,repeats=16)
    assert v['verified'] and v['qubits']<=128 and v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=11 and not any(v[t] for t in ('z_pow','selection_errors','word_errors','scratch_errors','phase_errors'))
    f=Path('bench')/name
    f.parent.mkdir(exist_ok=True)
    f.with_suffix('.kmb').write_bytes(raw)
    np.savez(f.with_suffix('.npz'),prev=x,nxt=y)
    g.safe_dump_json(f.with_suffix('.json'),dict(name=name,verify=v,meta=meta))
    print(name,v['expected_one_way'],v['qubits'],meta['engine'],v['seconds'],flush=True)
if __name__=='__main__':
    for src in sources:
        w=load_candidate_input(src)[0]
        if src==Z:
            with zipfile.ZipFile(Z) as z:
                for k in range(15):
                    bench(f'original_B{k}',*pair(w,k),(z.read(f'angle_k_{k}.kmb'),dict(engine='original'),'trajectory' if k else 'strict'))
        else:
            for k in [1,0]:
                x,y=pair(w,k)
                bench(f'base{len(w)}_B{k}',x,y,compile_best_hybrid_loader_v166(x,y,fast=True))
    for A in [1473,1408,1219,1297,1501]:
        cq=make_car5_quad_rows(A).astype(np.uint8)<<6
        x,y=[u^cq for u in make_pure_l15_pair(A,m=18,seed=1690+A)]
        print(inspect_batch_v166(x,y),flush=True)
        bench(f'm18_{A}',x,y,compile_best_hybrid_loader_v166(x,y,fast=True))
