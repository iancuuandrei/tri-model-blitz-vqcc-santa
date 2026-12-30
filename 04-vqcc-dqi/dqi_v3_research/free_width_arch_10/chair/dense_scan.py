# SPDX-License-Identifier: Apache-2.0
"""Every point and every functional. Fresh dense public phase on every lane.
The sparse input witness is used exclusively in the independent test oracle.
"""
from full_path import *
from carry17 import solve_gates as optimized
import projective as sampler
from chart import ops as linear_ops
from direct import seq as moments

def reference(quick):
    # The generator of the immutable moment file. Store only nonzero errors,
    # packed as (lane, error) in an array sorted first by field point.
    seed=0x76D310
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=102400,p=sampler.weights()),minlength=36)
    cells=np.empty((4096,1280),dtype=np.uint32)
    count=np.zeros(4096,np.int32);n=pos=0
    expected=data6()[COHORTS['weighted']]
    for weight,total in enumerate(hist):
        for start in range(0,int(total),4096):
            size=min(4096,int(total)-start)
            indices=np.arange(pos,pos+size)
            # Duplicate just the public sampling, without using any reference
            # denominator, numerator, roots rebuilt from moments or terminal K.
            labels=powers[np.stack([rng.choice(4095,size=weight,replace=False) for _ in range(size)]).T]
            values=rng.integers(1,4096,(weight,size),dtype=np.int32)
            sample=indices%79==0 if quick else slice(None)
            x,e=labels[:,sample],values[:,sample]
            eq(moments(x,e),expected[indices[sample],:70].T)
            z=x.ravel();idx=np.argsort(z,kind='stable')
            bypt=np.bincount(z,minlength=4096).astype(np.int32)
            assert max(count+bypt)<=cells.shape[1]
            slot=np.arange(len(z))-np.repeat(np.cumsum(bypt)-bypt,bypt)
            labels=z[idx]
            cells[labels,count[labels]+slot]=((n+idx%x.shape[1])<<12)|e.ravel()[idx]
            count+=bypt;n+=x.shape[1];pos+=size
    assert pos==102400 and not count[0] and n==(1297 if quick else 102400)
    source=hashlib.sha256()
    for x in range(1,4096):
        w=cells[x,:count[x]]
        w.sort()
        assert (w&4095).all() and (np.diff(w.astype(np.int64)>>12)>0).all()
        source.update(int(count[x]).to_bytes(4,'little'));source.update(w.tobytes())
    return cells,count,n,source.hexdigest()

def inspect_scan(s,d,k,oracle,roots):
    cells,count,n,src=oracle
    assert n==s.n and roots==count.sum()
    seed=0xEC02115
    rng=np.random.default_rng(seed)
    size=(n+7)//8;basis=hashlib.sha256()
    phase_ref=np.zeros(n,dtype=np.uint8)
    start=s.t_count();mid=s.next_mid;hits=0
    def plane(bits):return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    def bytes_plane(p):return p.to_bytes(size,'little')
    def bits(p):return np.unpackbits(np.frombuffer(bytes_plane(p),dtype=np.uint8),bitorder='little',count=n)
    for t in range(4095):
        x=int(powers[t])
        def evaluate(row):
            for i in range(1,len(row)):axpy(s,row[i],row[0],int(powers[t*i%4095]))
        evaluate(d)
        for u in d[0]:s.x(u)
        q=d[0][0];stack=[]
        for u in d[0][1:]:
            a=s.alloc(1);s.ccx(q,u,a);stack.append((q,u,a));q=a
        evaluate(k)
        s.apply_linear(k[0],linear_ops(int(I[x])))
        # At a locator root K(x)=x*e(x). At other points the emitted
        # coefficient is zero. Compare every bit on every lane at this cut.
        data=cells[x,:count[x]]
        lanes=data>>12
        z=np.zeros(n,dtype=np.uint8);z[lanes]=1
        assert s.v[q]==plane(z),(x,'selector')
        hits+=len(data)
        for b,u in enumerate(k[0]):
            public=rng.bytes(size);basis.update(public)
            mask=int.from_bytes(public,'little')&s.one
            z[lanes]=(data>>b)&1
            assert s.v[q]&s.v[u]==plane(z),(x,b,'payload')
            phase_ref[lanes]^=z[lanes]&bits(mask)[lanes]
            s.cz(q,u,mask)
        s.apply_linear(k[0],linear_ops(x));evaluate(k)
        for u,v,w in reversed(stack):
            m=s.hmr(w);s.pay_cz(m[0],u,v);s.settle(m)
        for u in d[0]:s.x(u)
        evaluate(d)
    goal=plane(phase_ref)
    assert hits==roots and s.phase==goal and 0<goal.bit_count()<n
    assert s.t_count()-start==s.next_mid-mid==45045
    no_scratch(s)
    return goal,dict(nonzero_points=4095,mask_family='independent public bit masks, one per point, bit and lane',
                    mask_seed=seed,mask_sha=basis.hexdigest(),support_sha=src,root_incidents=hits,
                    phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(bytes_plane(goal)).hexdigest(),
                    scan_T=s.t_count()-start,scan_masks=s.next_mid-mid,
                    selector_lane_pairs=4095*n,payload_basis_lane_pairs=4095*12*n,
                    failed_selectors=0,failed_payload_coefficients=0)

def main():
    check7();quick='--fast' in sys.argv
    x,y,v,stats,hits=cases(quick)
    oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
    assert len(x)==n+47 and stats['weighted']['counts']['supported']==n
    print('SOURCE',n,roots,oracle[3],flush=True)
    ans=program(x[-n:],y[-n:],oracle,roots,True,optimized,inspect_scan)
    if quick:return
    base=read(ROOT10/'receipts'/'joint_carry.json')['VERIFIED']
    assert json.loads(json.dumps(stats))==base['cohorts']
    for k in ('parts','forward_ops','return_ops','total_T','peak_Q'):
        assert ans[k]==base['physical'][k],k
    assert ans['rows']==102400 and ans['scan_ops']['CZ']==4095*12
    finish10('dense_scan',dict(cohort=stats['weighted'],physical=ans,
       scope='Same circuit on all weighted lanes. All binary coefficients compared with the original sparsely drawn field errors. Additional dense masks are test masks.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','competition controller and qualification']))
if __name__=='__main__':main()
