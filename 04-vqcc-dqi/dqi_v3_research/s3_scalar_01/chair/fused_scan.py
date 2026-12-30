# SPDX-License-Identifier: Apache-2.0
"""Connected, paired Euclidean solver. Check the original scan support,
69 omitted points via a public linear form on moments, and every HMR."""
from front import *
from fused_s17 import joint,g,model
sc=lib('pinned_scan_scalar',ROOT/'chair/scan.py','eb7758fcd4474542cf0a1a49e1ef516d1d85bc65a3e9dae80e2d1c10470bf005')
tr,ref,to_plane,execute=sc.tr,sc.ref,sc.to_plane,sc.execute
def opening(fast):
    cells,counts,n,src=ref.reference(fast)
    x=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    m=x[:102400:79 if fast else 1,:69]
    assert len(m)==n
    # Public dense mask for the opening, solved uniquely from 69 values.
    pts=np.array(tr.FULL[1:70],dtype=F.Z)
    mat=zeros(69,69);mat[:,0]=pts
    for j in range(1,69):mat[:,j]=mul(mat[:,j-1],pts)
    seed=0x5C76A
    selected=np.random.default_rng(seed).integers(0,4096,(69,1),dtype=np.uint16)
    q=F.lin(F.invmat(mat),selected)
    eq(F.lin(mat,q),selected)
    values=np.arange(4096,dtype=F.Z)
    gain=np.zeros_like(values)
    for c in q[::-1,0]:gain=mul(gain^c,values)
    act=zeros(n)
    for a in range(1,4096):
        w=cells[a,:counts[a]];act[w>>12]^=mul(gain[a],w&4095)
    want=to_plane((act&1).astype(np.uint8))
    # 828 referenced bits plus 12 unused moment wires.
    init=model.pack(m.T)+[0]*12
    s=g.ExactGateSim(init,n,0,840)
    for j,c in enumerate(q[:,0]):
        for i in range(12):
            if int(mul(c,1<<i))&1:s.z_ext(12*j+i,s.one)
    assert s.phase==want and s.v==init and s.t_count()==s.next_mid==0
    return dict(rows=n,seed=seed,points=69,equations=69,public_sha=sha(selected),
       monomial_sha=sha(q),support_sha=src,ops=dict(s.ops),T=0,peak_Q=840,
       phase_ones=want.bit_count(),failed_phases=0)
def main():
    q='--fast' in sys.argv
    op=opening(q)
    print('VERIFIED opening',op['rows'],op['phase_ones'],flush=True)
    v=execute(q,joint)
    assert v['scan']['support_sha']==op['support_sha']
    if not q:
        a=read(ROOT/'receipts/scan.json')['VERIFIED']
        b=read(ROOT/'receipts/fused_s17.json')['VERIFIED']
        for k in ('rows','input_sha','output_sha','scan','peak_Q'):assert v[k]==a[k]
        assert v['total_T']==a['total_T']-1200 and v['S3_T']==b['total_T']
        assert v['sign_lane_pairs']==b['sign_lane_pairs']+40260*v['rows']
    save('fused_scan',dict(connected=v,opening=op),dict(scope='Physical S3+4026 scan and return, linear opening checked separately. No compiler, no verifier, no charged or certified score.'))
if __name__=='__main__':main()
