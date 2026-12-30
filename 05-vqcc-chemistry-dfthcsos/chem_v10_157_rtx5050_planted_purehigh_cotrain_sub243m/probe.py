# SPDX-License-Identifier: Apache-2.0
import os
os.environ.setdefault('RSS_N4','210000000')
from guard_n4 import setup_apache_paths,safe_dump_json,peak_rss_bytes,sha256_bytes
setup_apache_paths()
import numpy as np
from car5_quad_143 import make_car5_random_rows,convert_words_to_car5
from engine47_v10 import compile_47_v10,detect_invariant_controls
from verify136 import verify_single_kmb
from pathlib import Path
out=Path('probe');out.mkdir(exist_ok=True)
def compare(a,b,name):
    x=detect_invariant_controls(a,b,low_bits=4)
    raw,meta,mode=compile_47_v10(a,b,mode='planted',use_t_hyperplane=True,n_gl11=0,max_ccz=0)
    v=verify_single_kmb(raw,a,b,mode=mode,salt='157-'+name,repeats=16)
    (out/(name+'.kmb')).write_bytes(raw)
    np.savez(out/(name+'.npz'),prev=a,nxt=b)
    summary=dict(name=name,ccx=v['expected_one_way'],qubits=v['qubits'],n_high=len(x['planted_high_masks']),sha=sha256_bytes(raw),rss=peak_rss_bytes())
    print(summary,flush=True)
    safe_dump_json(out/(name+'.json'),dict(summary=summary,verified=v,mode=mode))
if __name__=='__main__':
    with np.load('inputs/topo_car5_37.npz') as z:
        words,_=convert_words_to_car5(z['angle_words'],z['tree_edges'],make_car5_random_rows(1473,seed=157))
    rng=np.random.default_rng(157)
    for m in (16,20,14):
        masks=np.array([(1<<((30-m+4-k)//5))-1 for k in range(5)],dtype='u1')
        a,b=words[:,65:70],words[:,70:75]
        def dither():return rng.integers(0,16,size=(93,5),dtype='u1')[np.arange(len(a))//16]&masks
        h=dither()
        b=(b&~masks)|h
        compare(a,b,f'm{m}_entry')
        compare((a&~masks)|dither(),b,f'm{m}_independent')
        compare((a&~masks)|h,b,f'm{m}_shared')

