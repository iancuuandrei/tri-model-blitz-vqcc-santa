# SPDX-License-Identifier: Apache-2.0
"""A separate H from a weighted length-62 infinity chart and eight finite constraints."""
from unit import *
def process(fast):
    z=dll("close")
    x=inp(fast)
    if fast:x=x[:186]
    n=len(x);q=np.array(ROOTS,np.uint16)
    a=np.empty_like(x);call(z.startS,x,a)
    h=sha(a)
    for i in range(61,-1,-1):a[:,i+8]^=a[:,i+1]^vmul(a[:,i],np.full(n,C0,np.uint16))
    out=np.empty_like(a);packet=np.empty_like(a);result=np.empty_like(a)
    stats=np.zeros((2,97),np.int64);start=time.monotonic()
    for pos in range(0,n,2048):
        sl=slice(pos,pos+2048);tab=stats[int(pos>=102400)]
        try:call(z.solve7,a[sl],q,out[sl],packet[sl],result[sl],tab)
        except AssertionError as e:raise AssertionError((pos+tab[96],str(e)))
        assert np.array_equal(a[sl],result[sl])
        if pos%32768==0 or pos+2048>=n:print("VERIFIED close",min(n,pos+2048),round(time.monotonic()-start,2),flush=True)
    for i in range(62):result[:,i+8]^=result[:,i+1]^vmul(result[:,i],np.full(n,C0,np.uint16))
    assert sha(result)==h
    counts=np.bincount(np.count_nonzero(x[:,:35],axis=1),minlength=36)
    assert np.array_equal(stats[:,32:68].sum(axis=0),counts)
    _,ref,_=parent(x);assert np.array_equal(out,ref)
    print("VERIFIED closure ranks",stats[0,68:78].tolist(),stats[1,68:78].tolist(),flush=True)
    if fast:return
    assert sha(out)==load(HOME/'receipts'/'unit.json')['sha_output']
    assert h==load(HOME/'receipts'/'pencil.json')['sha_input']
    for entry in stats:
        assert sum(entry[:32])==sum(entry[32:68])==sum(entry[68:78])
        assert all(sum(entry[i:i+4])==sum(entry[:32]) for i in range(80,96,4))
    info=[dict(smaller_degree=v[:32].tolist(),true_rank=v[32:68].tolist(),no_matrix=int(v[68]),rank_0_to_8=v[69:78].tolist(),
         four_quadratic_steps=v[80:96].reshape(4,4).tolist()) for v in stats]
    np.save(HOME/'tmp'/'weighted_pair.npy',out,allow_pickle=False)
    np.save(HOME/'tmp'/'closure_packet.npy',packet,allow_pickle=False)
    write('close',dict(VERIFIED=dict(scope="Exact classical H from 62 weighted moments and eight original head words. Verified four quadratic completions, 8x9 rank and inverse.",
        weighted=102400,directed=n-102400,moments_sha=h,preprocessed_sha=sha(a),packet_sha=sha(packet),pair_sha=sha(out),c=C0,
        quadratic_constants=ROOTS,stats=info,step_order=['zero_short','zero_long','balanced_linear','other'],packet_bits=840,
        errors=0,restoration_errors=0,peak_RSS_bytes=peak()),PROJECTED=dict(T_forward=None,T_inverse=None,peak_Q=None)))
if __name__=="__main__":process('--fast' in sys.argv)
