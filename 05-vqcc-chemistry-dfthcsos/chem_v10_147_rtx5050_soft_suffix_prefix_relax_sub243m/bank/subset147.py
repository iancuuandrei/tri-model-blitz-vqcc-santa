# SPDX-License-Identifier: Apache-2.0
"""After the prefix, choose writes that retain several quadratic directions in the remaining span."""
from pathlib import Path
src=Path('lifted147.py').read_text()
a=src.index('    # PHASE 2.5:')
src=src[:a]+'''    # #147 rank search only rearranges the un-emitted suffix.
    assert unemitted==list(range(10,96)) and neligible==11
    S=free_steer+pool_vals_steer+[z&mask_steer for p in pairs[11:] for z in p[3:]]
    mat=np.unpackbits(np.array([list(x.to_bytes(23,'little')) for x in S],dtype='u1'),axis=1,bitorder='little').T
    Z=d._gf2_nullspace(mat)
    assert len(Z)<=31 and len(S)==206
    rel=np.ascontiguousarray(Z[:,36:].T.astype('u4')@(np.uint32(1)<<np.arange(len(Z),dtype='u4')),'u4')
    order=np.zeros(85,'i4')
    f=ctypes.CDLL(str(Path(__file__).with_name('order147.dll'))).choose147
    width=int(os.environ.get("WIDTH147","25"))
    score=f(ctypes.c_void_p(rel.ctypes.data),width,cut-11,1200000,pose_seed,ctypes.c_void_p(order.ctypes.data))
    order[width:]=np.arange(width,85)
    assert score>0 and sorted(order)==list(range(85))
    pairs=pairs[:11]+[pairs[i+11] for i in order]
    suf_cut=free_steer+[z&mask_steer for p in pairs[cut:] for z in p[3:]]
    anc_cands=d._intersect_spans(pool_vals_steer,suf_cut,H_steer)
    print("POOL",len(anc_cands),score,order[:12],flush=True)
    anchors_steer=anc_cands[:n_keep_anc]
    assert len(anchors_steer)==n_keep_anc
''' +src[a:]
Path('pool147.py').write_text(src)
b=Path('ordertry147.py').read_text().replace('from lifted147','from pool147').replace("os.environ['TRACE147']=sys.argv[4]","os.environ['WIDTH147']=sys.argv[8];os.environ['TRACE147']=sys.argv[4]")
Path('trypool147.py').write_text(b)
