# SPDX-License-Identifier: Apache-2.0
"""Diagnostic #131 3|8 leaders and #136 4|7 compilation for the pure-L15 controls. No leaderboard claim."""
import os,sys,time,json,gc,hashlib
from pathlib import Path
os.environ['RSS136']='205000000'
import guard136 as guard
# Reuse the local workspace guard in the upstream shared helper imports.
# #131 has one library under WORK_DIR, mirrored here byte-for-byte.
sys.modules['guard131']=guard
import engine47_v10 as compiler
from stream38_cczif import compile_38_cczif
from verify136 import decode_kmb,prove_symbolic,serialize_ops
import numpy as np
root=guard.WORK_DIR
def one(q,j):
    t0=time.monotonic()
    nxt=q[:,j*5:j*5+5].copy()
    prev=q[:,j*5-5:j*5].copy() if j else np.zeros_like(nxt)
    digest=hashlib.sha256(prev.tobytes()+nxt.tobytes()).hexdigest()
    dest=root/'pricing'/(digest+'.json')
    if dest.exists():return json.loads(dest.read_text())
    for plans in ['dense',['8+7_closed'],['555'],['8+4_closed'],None]:
        try:
            if plans=='dense':
                if len(q)!=1588 or np.count_nonzero(np.any(np.unpackbits((prev^nxt)[...,None],axis=-1),axis=0))!=35:continue
                kmb,meta=compile_38_cczif(prev^nxt,mode='sign_high',nanchor=4,nseeds_plane=1,cap=20,locksize=12,speed=4.0,max_ccz=0,seed=135+j)
                meta.update(L=15,plan_name='131_sign_high')
                mode='sign'
            else:kmb,meta,mode=compiler.compile_47_v10(prev,nxt,mode='sign',use_t_hyperplane=False,n_gl11=0,n_subspaces=1,max_ccz=0,seed=135+j,plans_filter=plans)
        except (AssertionError,ValueError,RuntimeError) as err:
            if plans=='dense':print('dense fallback',str(err),flush=True)
            continue
        nq,ops=decode_kmb(kmb)
        assert nq<=128 and kmb==serialize_ops(ops,j=5,ns=11)
        assert all(o[0] not in ('Z_POW','CCZ') for o in ops)
        ccx=sum(o[0]=='CCX' for o in ops)
        assert ccx==meta['expected_one_way']
        prove_symbolic(ops,nq,prev,nxt,mode=mode)
        row=dict(j=j,sha256=guard.sha256_bytes(kmb),endpoint_hash=digest,qubits=nq,ccx=ccx,plan=meta['plan_name'],rank=meta['rank'],L=meta['L'],elapsed=time.monotonic()-t0,peak_rss=guard.peak_rss_bytes())
        dest.with_suffix('.kmb').write_bytes(kmb)
        guard.safe_dump_json(dest,row)
        print(json.dumps(row),flush=True)
        return row
    raise RuntimeError(j)
def price(tag,subset):
    with np.load(root/'exports'/(tag+'.npz')) as z:q=z['angle_words']
    rec=[]
    for j in subset:
        rec.append(one(q,j))
        gc.collect()
    if len(rec)==15:
        out=dict(name=tag,file_sha=guard.sha256_file(root/'exports'/(tag+'.npz')),pass_ccx=sum(r['ccx'] for r in rec),loaders=rec)
        guard.safe_dump_json(root/'receipts'/(tag+'.cost.json'),out)
        print(tag,out['pass_ccx'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='probe':
        price('24_63_24_l12_2',[0,12])
    else:
        for tag in sys.argv[1:]:price(tag,range(15))


