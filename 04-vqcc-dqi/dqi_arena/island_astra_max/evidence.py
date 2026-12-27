"""Reproduce the scaled proof, structured edge cases and the result manifest."""
import hashlib
import json
from pathlib import Path
import numpy as np
import kickmix as km
from verify import sample, simulate, syndromes, exhaustive, score


def check_digest(path,sha):
    with Path(path).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==sha


def scaled():
    c=km.Circuit.from_file('scaled.kmb')
    assert c==km.Circuit.from_file('scaled.kmx')
    for line in str(c).splitlines():
        if ' if b' in line and int(line.split(' if b')[1])<21:
            assert line.startswith(('Z ','CZ '))
    p,v=exhaustive(3,2)
    assert p.shape==(2,1079)
    record=np.tile(np.column_stack([np.zeros(21,bool),np.eye(21,dtype=bool)]),1079)
    ret=simulate(c,3,np.repeat(p,22,axis=1),np.repeat(v,22,axis=1),seed=442,record=record)
    assert not ret['error'].any()
    return dict(patterns=1079,mask_vectors_per_pattern=22,
                actual_kickmix_shots=len(ret['error']),failures=0,
                record_masks_by_linearity=1<<21,logical_pairs=1079*(1<<21),
                isolated_zero_first_moment=int(((syndromes(3,p,v)[0]==0)&(v[1]!=0)).sum()))


def stress(c):
    # All weights, independent uniform positions, and one-hot phase probing
    # every bit at all 35 errors on a weight-35 input plus one known zero.
    pos,val=sample(12,35,256,46283,True)
    rng=np.random.default_rng(5394)
    for k in range(36):
        val[:,k]=0
        val[:k,k]=rng.integers(1,4096,size=k,dtype=np.int32)
    p,v=pos[:,35],val[:,35]
    empty=next(x for x in range(4095) if x not in p)
    basis=(np.append(p,empty)[:,None]*12+np.arange(12)).ravel()
    pos=np.column_stack([pos,np.tile(p[:,None],len(basis))])
    val=np.column_stack([val,np.tile(v[:,None],len(basis))])
    count=pos.shape[1]
    gf=km.GF2Field(12,modulus=0x1053,primitive_element=2)
    challenges=[]
    for w in [2,3]:
        # Barycentric weights force moments 0 through w-2 to vanish.
        points=[gf.pow(2,i) for i in range(w)]
        magnitudes=[]
        for x in points:
            denominator=x
            for y in points:
                if x!=y:
                    denominator=gf.mul(denominator,x^y)
            magnitudes.append(gf.invert(denominator))
        cp=np.zeros((35,12*w),np.int32)
        cv=np.zeros_like(cp)
        for k,magnitude in enumerate(magnitudes):
            cp[k,:]=k
            cv[k,:]=magnitude
        h=syndromes(12,cp,cv)
        assert not h[:w-1].any() and np.all(h[w-1]==1)
        challenges.append((w,magnitudes))
        pos=np.column_stack([pos,cp])
        val=np.column_stack([val,cv])
    record=np.zeros((49140,pos.shape[1]),bool)
    record[:,:256]=rng.integers(0,2,(49140,256),dtype=bool)
    record[basis,np.arange(256,count)]=1
    record[np.arange(24),np.arange(count,count+24)]=1
    record[np.arange(36),np.arange(count+24,count+60)]=1
    result=simulate(c,12,pos,val,seed=931211,record=record)
    assert not result['error'][:count+24].any()
    assert not result['scratch'].any() and not result['syndrome'].any()
    assert result['phase'][count+24:].any()
    return dict(all_weights_0_to_35=256,weight35_one_hot_and_empty=len(basis),
                regular_failures=int(result['error'][:count].sum()),
                syndrome_failures=int(result['syndrome'].sum()),
                scratch_failures=int(result['scratch'].sum()),
                forced_pivots=[dict(weight=w,positions=list(range(w)),magnitudes=v,
                    zero_prefix=w-1,one_hot_shots=w*12,
                    phase_failures=int(result['phase'][count:count+24].sum() if w==2
                                       else result['phase'][count+24:].sum()))
                    for w,v in challenges])


def assemble():
    def read(name):
        return json.loads(Path(name).read_text())
    def check(stem):
        b=read(stem+'.build.json')
        check_digest(stem+'.kmb',b['sha256'])
        return b
    best=check('dqi_astra')
    method='stream.verify.json' if Path('stream.verify.json').exists() else 'dqi_astra.verify.json'
    trial=read(method)
    assert trial['sha256']==best['sha256']
    assert trial['shots']==102400
    assert all(best[k]==trial[k] for k in ['Q_peak','N_Toffoli','N_T','instructions'])
    s=check('scaled')
    s.update(scaled())
    summary=dict(benchmark='dqi',evidence='kickmix 0.1 local random trials; no private verifier or salt',
        registers={'s':840,'c':49140},field_modulus='0x1053',alpha=2,
        **{k:trial[k] for k in ('Q_peak','N_Toffoli','N_T','Q2T','eps_plus','R_eps','S_dqi',
                              'speedup_vs_2_44e13','shots','failures')},
        baseline={'Q_peak':1893,'N_Toffoli':5725461,'approximate_S':2.44e13},
        build=best,simulation=trial,scaled=s,structured=read('structured.json'),
        comparison_note='Same errors and OPI distribution. Independent mask and HMR streams when batch sizes differ.',
        variants=[dict(name=label,**read(stem+'.verify.json')) for label,stem in (
            ('linear quotient only','initial'),('quadratic fallback','lookahead_trial'),
            ('fused, two-polynomial recovery','packed_trial'))],
        omitted_cases=['degree gaps above two','more than two successive zero low locator coefficients during recovery'])
    header=Path('raw_header.json')
    if header.exists():
        raw=read(str(header))
        assert raw['sha256_kmb']==best['sha256']
        assert raw['three_qubit_ops']==trial['N_Toffoli'] and raw['angles']==0
        summary['binary_header']=raw
    if method=='stream.verify.json' and Path('dqi_astra.verify.json').exists():
        extra=read('dqi_astra.verify.json')
        if extra['sha256']==best['sha256'] and extra['batch']!=trial['batch']:
            summary['same_errors_different_mask_stream']=extra
    Path('results_dqi_astra.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:v for k,v in summary.items() if not isinstance(v,(dict,list))})


if __name__=='__main__':
    import sys
    if '--stress' in sys.argv:
        res=stress(km.Circuit.from_file('dqi_astra.kmb'))
        Path('structured.json').write_text(json.dumps(res,indent=2)+'\n')
        print(res)
    else:
        assemble()

