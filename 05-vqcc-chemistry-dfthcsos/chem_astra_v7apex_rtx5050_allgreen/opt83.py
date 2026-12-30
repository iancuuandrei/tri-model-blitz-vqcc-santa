# SPDX-License-Identifier: Apache-2.0
"""Try the #77 asymmetric split and native steering, then re-prove the best complete pass."""
from emit import *
from wide83 import compile_leader_38
from asym83 import compile_follower_47

def polish(path,mode):
    path=Path(path);f=path.with_suffix('.emitted_ccx.json')
    old=json.loads(f.read_text()) if f.exists() else measure(path)
    z=dict(np.load(path,allow_pickle=False));aw,_=plant(z['angle_words'],z['tree_edges'])
    assert len(aw)==1473 and sha(path)==old['archive_sha256']
    for orig in old['loaders']:
        k,m=orig['k'],orig['m']
        if (m<=24 and mode=='leaders') or (m>24 and mode=='followers'):continue
        y=aw[:,k*5:k*5+5]
        x=aw[:,k*5-5:k*5] if k else np.zeros_like(y)
        dest=Path(orig['trace'])
        now=time.perf_counter()
        if m<=24 and orig['ccx']<=int(95+7.5*m-14):continue
        if m>24 and orig['ccx']<=(284 if k==0 else 273):continue
        if m<=24:
            dt=([16,14,12,10] if m==24 else [14,12,10,8]) if m%2==0 else [15,13,11,9]
            attempts=[lambda:compile_follower_47(aw,k,G16,split_bit=2,seed=177,beam_w=72,n_restarts=3,
                           dt1_list=[16,14,12,10],dt2_list=([16,14,12,10] if m%2==0 else [15,13,11,9]),n_threads=1)]
        else:
            attempts=[lambda:compile_leader_38(aw,k,controls(len(aw)),seed=177,n_threads=1,
                            n_pref_lock=13,n_keep_anc_override=9 if k==0 else 2,d_target_list=[18,16])]
        for fn in attempts:
            try:ops,s=fn()
            except (AssertionError,ValueError) as ex:
                print(k,'failed',repr(ex),flush=True);continue
            v=verify_trace(ops,x,y)
            assert v['ccx']==s['ccx']==s['low']+s['high']+s['writes']
            print(k,m,orig['ccx'],s['ccx'],round(time.perf_counter()-now,2),flush=True)
            if s['ccx']>=orig['ccx']:continue
            if m>24:s.update(solver='3+8_wide',beam_w=96,n_restarts=4,seed=177,n_pref_lock=13,keep_anc=9 if k==0 else 2)
            s.update(v)
            s.update(k=k,m=m,L=orig['L'],mixed_at_M16=pure(aw),sha256_transition=orig['sha256_transition'],
                     FWD=True,REV=True,HMR_phase_zero=True)
            # Retain the prior valid proof as well.
            keep=dest.with_name(dest.stem+'.initial.gz')
            if not keep.exists():keep.write_bytes(dest.read_bytes())
            b=json.dumps(dict(stats=s,ops=ops),default=lambda v:v.item(),separators=(',',':')).encode()
            tmp=dest.with_suffix('.pending')
            tmp.write_bytes(gzip.compress(b,compresslevel=2,mtime=0));tmp.replace(dest)
    return measure(path)
if __name__=='__main__':polish(*sys.argv[1:])


