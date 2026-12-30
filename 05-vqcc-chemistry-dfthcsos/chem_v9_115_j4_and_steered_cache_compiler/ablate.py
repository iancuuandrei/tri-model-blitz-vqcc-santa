# SPDX-License-Identifier: Apache-2.0
"""Disable all permutation products' low shifts with identical input words."""
from campaign import *
for A,J,r,K in [(1588,5,20,68),(1501,5,20,68),(1588,4,20,68),(1588,5,16,68),(1501,5,30,68),(1219,5,30,None),(1219,4,24,None),(1219,4,20,None)]:
 w=table(A,J,r,K)
 name=f'{A}_J{J}_r{r}_K{K or 0}'
 path=ROOT/'ablation'/name/'angle_k_0.kmb'
 if path.with_suffix('.json').exists():continue
 k,p,n=next(chunks(w,J))
 refdir='additional' if J==5 and r in (16,20) else 'steered'
 base=ROOT/refdir/name/'angle_k_0.json'
 orig=json.loads(base.read_text())
 q=compile_mixed(p,n,r,K,115,orig['tries'],0,orig.get('search',2))
 q.update(k=k,input_sha256=digest(FILES[A].read_bytes()),table_sha256=digest(w.astype('u1').tobytes()),
          with_swaps=orig['ccx'],baseline_path=orig['path'])
 assert q['off_pairs']==orig['off_pairs'] and q['class_helpers']==orig['class_helpers']
 save(path,q,p,n,115)
