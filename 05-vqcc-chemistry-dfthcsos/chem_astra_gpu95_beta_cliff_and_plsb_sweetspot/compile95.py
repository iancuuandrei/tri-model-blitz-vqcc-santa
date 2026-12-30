# SPDX-License-Identifier: Apache-2.0
"""Astra 95. Bank residuals, pure-high controls and a leader with no input controls."""
from leader94 import *
import v8_plsb_splitL_patch as v8
from locks94 import design,rref
import leaderplant94 as lp
from working_set import peak_rss
def validate(x,y,C,planted,fb):
    assert fb in (0,2)
    d=np.arange(1473)>>4
    a,b=(v8._rot_arr(col.dbits(z),C)[:,[j for j,m in C]] for z in (x,y))
    if not x.any():
        assert planted
        a=b
    if planted:
        assert np.array_equal(a[16*fb:],b[16*fb:])
        assert np.array_equal(a[16*fb:],a[::16][d[16*fb:]])
    else: assert np.array_equal((a^b)[16*fb:],(a^b)[::16][d[16*fb:]])
    return int(np.count_nonzero(a[:16*fb]^b[:16*fb]))
def emit(x,y,C,plant,fb,k,path,fast=True):
    C=rref(C);r=len(C);m=30-r
    dev=validate(x,y,C,plant,fb)
    if k==0 and not fb:
        assert not x.any()
        gs=groups(x,y,m,'87')
        best=None
        for seed in range(94,103):
            try:ops,st=lp.assemble(x,y,gs,0,seed,False)
            except (ValueError,AssertionError):continue
            if best is None or st['ccx']<best[1]['ccx']:best=(ops,st)
            if fast or st['hi']<=87:break
        assert best
        ops,st=best
        z=dict(ccx=st['ccx'],hi=st['hi'],lo=st['lo'],main_writes=st['W'],r_planted=0,r_patch=0,
               patch_writes=0,patch_extra_lo=0,seed=st['seed'],group_spec='87')
    else:
        for i in range(12):
            try:
                z=v8.compile_decoupled_plsb_follower(x,y,C,free_banks=fb,patch_mode='full' if fb else 'none',
                    group_spec='555' if k else '87',seed=84+i,bw=8,tries=2)
                ops=z.pop('trace_ops')
                z['seed']=84+i
                break
            except (AssertionError,ValueError,StopIteration) as exc:
                if i==11:raise
                if i==0:print('retry',k,r,fb,repr(exc),flush=True)
        assert z['m_eff']==m
    replay=verify(ops,x,y,path)
    assert replay['ccx']==z['ccx']
    return dict(**replay,k=k,r=r,m=m,planted=bool(plant),fb=fb,checks=C,bank_deviations=dev,parts=z)
def fixture95(r,plant,fb):
    rng=np.random.default_rng(95200+r); n=1473; bank=np.arange(n)>>4
    C=rref(design(r,2041))
    H=np.array([col.unpack(m,30) for _,m in C])
    s=rng.integers(0,2,(93 if plant else n,r),dtype=np.uint8)
    if plant:s=s[bank]
    a=[]
    for k in range(15):
        p=rng.integers(0,2,(n,30),dtype=np.uint8)
        sy=s if plant else s^rng.integers(0,2,(93,r),dtype=np.uint8)[bank]
        p[:,[j for j,_ in C]]^=(p@H.T&1)^sy
        if fb:p[:16*fb]=rng.integers(0,2,(16*fb,30),dtype=np.uint8)
        w=p.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1'))
        a.append(w^((w&32)<<1)^planted_shift(n)[:,:5])
    return np.hstack(a),C
def total(rows,q):
    assert [z['k'] for z in rows]==list(range(15))
    stats=dict(rows=rows,word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),phase_all_outcomes=True,hmr_residual=0,z_pow=0,
        max_nq=max(z['nq'] for z in rows),peak_host_bytes=peak_rss(),status_tag='VERIFIED')
    for key in ('ccx','checked','killed','mutations','hmr','gates'):stats[key]=sum(z[key] for z in rows)
    assert stats['killed']==stats['mutations']==90 and stats['checked']==44190 and stats['max_nq']<=128
    return stats
def synthetic(chains=False):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    root=D/'synthetic';root.mkdir(exist_ok=True)
    records=[]; t0=time.time()
    for r in ([8,6] if chains else [8,6,7,9,10]):
        for plant in ([1] if chains else [1,0]):
            for fb in [0,2]:
                q,C=fixture95(r,plant,fb)
                folder=root/f'r{r}_p{plant}_fb{fb}';folder.mkdir(exist_ok=True)
                np.save(folder/'fixture.npy',q)
                rows=[]
                for k in (range(15) if chains else ([1,0] if plant and r in (6,8) else [1])):
                    js=folder/f'B{k:02d}.json'
                    path=folder/f'B{k:02d}.json.gz'
                    if js.exists():
                        z=json.loads(js.read_text());assert sha(path)==z['sha256']
                    else:
                        z=emit(*col.ends(q,k),C,plant,fb,k,path)
                        dump(js,z)
                    print(folder.name,k,z['ccx'],z['nq'],z['parts']['main_writes'],z['parts']['r_planted'],z['parts']['patch_writes'],z['parts']['patch_extra_lo'],round(time.time()-t0,2),peak_rss(),flush=True)
                    rows.append(z)
                    if not chains:
                        records.append(z)
                        dump(root/'sweep.json',dict(rows=records,peak_host_bytes=peak_rss(),status_tag='VERIFIED'))
                if chains:
                    st=total(rows,q);dump(folder/'proof.json',st)
                    print('full',folder.name,st['ccx'],st['checked'],st['killed'],flush=True)
if __name__=='__main__':synthetic('--chains' in sys.argv)
