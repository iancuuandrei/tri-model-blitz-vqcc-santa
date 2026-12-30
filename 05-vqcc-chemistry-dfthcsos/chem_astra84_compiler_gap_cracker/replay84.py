# SPDX-License-Identifier: Apache-2.0
"""Independent, salt-free gate replay of the retained experiment population."""
from pack84 import *
def weights(ops):
    freq=[];stop=0
    for i,op in enumerate(ops):
        if op[0]!='CCX' or not 11<=op[-1]<46 or (op[-1]-11)%7==6:continue
        # The conjugation expands to t0->t1,...,t0->tn, a palindromic
        # product and the exact reverse fanout. Consume each bracket once.
        t=op[-1];j=i-1
        while j>=stop and ops[j][0] in ('CX','X') and not (ops[j][0]=='CX' and ops[j][1]==t):j-=1
        c=1
        while j>=stop and ops[j][0]=='CX' and ops[j][1]==t and 11<=ops[j][2]<46:
            c+=1;j-=1
        stop=2*i-j
        assert ops[j+1:i]==ops[i+1:stop][::-1]
        freq.append(c)
    return freq
def audit():
    allrows=[];total=0
    for p in sorted(Path('proof').glob('*.kmb')):
        tag=p.stem;s=read(f'runs/{tag}.json');raw=p.read_bytes()
        assert digest(raw)==s['sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
            x,y=z['prev'],z['post']
        v=audit_bytes(raw,x,y)
        for key in ['nq','ccx','hmr','ops']:assert v[key]==s[key],(tag,key)
        assert s['checked_fwd']==s['checked_rev']==1473 and s['phase_residuals']==s['scratch_leaks']==0
        assert s['mutations_total']==s['mutations_rejected']==21 and s['z_pow']==0 and s['ccx']==s['hi']+s['lo']+s['W']
        assert s['nq']<=128 and s['max_id']<699050
        w=s.get('fan_weights')
        if tag in ('reference_1','reference_12','reference_14','native_1','late_77_14','late_f10_14'):
            ww=weights(km.decode_kmb(raw)[2])
            assert len(ww)==s['W']
            if w:assert sorted(ww)==sorted(w),(tag,ww,w)
            w=ww
        r=dict(tag=tag,k=s['k'],nq=v['nq'],ccx=v['ccx'],lo=s['lo'],hi=s['hi'],W=s['W'],hmr=s['hmr'],ops=s['ops'],max_id=s['max_id'],
            exact_fwd=1473,exact_rev=1473,phase_residuals=0,scratch_leaks=0,mutations=21,killed=21,peak=s['peak_bytes'],
            sha256=s['sha256'],endpoints_sha256=sha(p.with_suffix('.npz')),receipt_sha256=sha('runs/'+tag+'.json'))
        if w:r.update(max_fanout=max(w),weight_at_least_three=sum(v>=3 for v in w))
        allrows.append(r);total+=s['mutations_rejected']
        if len(allrows)%10==0:print(len(allrows),tag,rss(),flush=True)
    save('replay.json',dict(records=allrows,peak=rss(),count=len(allrows),mutations=total,distinct_gate_files=len(set(x['sha256'] for x in allrows))))
    print(len(allrows),total,rss(),flush=True)
if __name__=='__main__':audit()
