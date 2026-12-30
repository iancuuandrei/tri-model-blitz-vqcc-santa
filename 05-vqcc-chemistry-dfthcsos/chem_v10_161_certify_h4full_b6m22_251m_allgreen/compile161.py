# SPDX-License-Identifier: Apache-2.0
from run161 import *
import v10_hybrid_compile_v159 as h
print(limit.check())
assert Path(h.__file__).parent==comp
words,_,_=h.load_candidate_input(source)
assert g.sha256_bytes(words.tobytes())==json.loads(Path('verify_logs/raw_input.json').read_text())['angle_sha256']
jobs=sys.argv[2];seed=int(sys.argv[3])
out=root/'build'/str(seed)
out.mkdir(exist_ok=True)
for k in map(int,jobs.split(',')):
    if seed!=159 and (root/f'build/159/b{k}.json').exists():continue
    print('start B',k,flush=True)
    t=h.time.monotonic()
    prev,nxt=pair(words,k)
    b,meta,mode,structure=h.compile_best_hybrid_loader_v159(prev,nxt,seed=seed+17*k,deep=True)
    print(k,meta['engine'],meta['ccx'],meta['ccz_if'],meta['all_candidate_costs'],flush=True)
    receipt=h.verify_single_kmb(b,prev,nxt,mode=mode,zero_rels=meta.get('zero_rels') if mode=='zero_mask' else None,salt=f'161-{k}-{seed}',repeats=16)
    assert receipt['verified'] and receipt['qubits']<=128 and receipt['z_pow']==0 and receipt['mutations_rejected']>=11
    assert receipt['shots_per_addr_per_dir']==64 and not any(receipt[key+'_errors'] for key in ['word','phase','selection','scratch'])
    path=out/f'angle_k_{k}.kmb'
    path.write_bytes(b)
    rec=dict(k=k,deep=True,seed=seed+17*k,mode=mode,meta=meta,verify=receipt,elapsed_s=h.time.monotonic()-t,limits=limit.check(),sha256=g.sha256_file(path))
    g.safe_dump_json(out/f'b{k}.json',rec)
    print('verified',k,receipt['qubits'],receipt['mutations_rejected'],rec['elapsed_s'],limit.check())
    h.gc.collect()

