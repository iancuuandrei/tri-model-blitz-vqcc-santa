# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('lock144.py').read_text()
a=src.index('    ord_arr = ')
b=src.index('    H_sub_steer',a)
src=src[:a]+'''    # #147 rank of restricted relations determines residual span exactly.
    vec=free_steer+all_pair_steer
    mat=np.unpackbits(np.array([list(x.to_bytes(23,'little')) for x in vec],dtype='u1'),axis=1,bitorder='little').T
    Z=d._gf2_nullspace(mat)
    assert len(Z)<=31
    rel=np.ascontiguousarray(Z[:,len(free_steer):].T.astype('u4')@(np.uint32(1)<<np.arange(len(Z),dtype='u4')),'u4')
    order=np.zeros(W_cnt,'i4')
    f=ctypes.CDLL(str(Path(__file__).with_name('order147.dll'))).choose147
    score=f(ctypes.c_void_p(rel.ctypes.data),W_cnt,n_pref_lock,8000000,seed,ctypes.c_void_p(order.ctypes.data))
    assert score>0 and sorted(order)==list(range(W_cnt))
    pairs=[pairs_raw[int(i)] for i in order]
    print('ORDER',score,'ranks',[len(d._span(free_steer+[z & mask_steer for p in pairs[i:] for z in p[3:]])) for i in range(n_pref_lock,13)],flush=True)
''' +src[b:]
src=src.replace('if rem_lock and d_cur >= prefix_start:', 'if rem_lock and d_cur >= prefix_start:').replace('            else:\n                if debug:\n                    print(f"    [cache89] lock MISS', '            else:\n                if allow_stalls is False:raise ValueError("missed zero-stall prefix")\n                if debug:\n                    print(f"    [cache89] lock MISS')
Path('lock147.py').write_text('# Modified for #147, Apache-2.0\n'+src)
src=Path('build147.py').read_text().replace('from lock144','from lock147').replace('if alt:args.update(seed=alt,max_ccz=0,prefix_budget=88000000)',"""if alt:args.update(seed=alt%10000,max_ccz=0,prefix_budget=70000000,n_pref_lock=alt//10000,allow_stalls=False,debug=True)""")
Path('zero147.py').write_text(src)
