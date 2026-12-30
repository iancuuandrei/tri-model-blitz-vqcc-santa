"""Audit the measured gate ledger and the stored full-domain evidence."""
from hybrid import *
import hashlib

def read(name):return json.loads((ROOT/name).read_text())
def parity_audit(full):
    tbl=rule17()
    assert tbl.shape==(128,64,16) and int(np.abs(tbl).max())==20
    assert np.abs(np.diff(tbl,axis=1)).max()<=2
    h=hashlib.sha256()
    hits=0;bad=0;lo=0;hi=0
    limit=N if full else 65536
    for i in range(0,limit,65536):
        x=np.arange(i+1,min(i+65536,limit)+1,dtype=np.int64)
        _,_,_,d,g=inputx(x)
        D,z,a,K,R,T,r,_,_=first9(g,d,True,tbl)
        assert np.array_equal(K&3,2*(1^((d>>4)&1)))
        sign,mid,registers=decode3(D,d,True,tbl)
        assert np.array_equal(sign,(R<0)) and np.array_equal(mid,(r>>1)&3)
        assert np.array_equal(inverse_parity_shift(R,z,d),a)
        err=8192*g-(2*(~D)+1)*d-128*registers[2]
        lo=min(lo,int(err.min()));hi=max(hi,int(err.max()))
        hits+=int(((g==0)&(((d>>4)&1)==0)).sum())
        bad+=int(np.sum(((z>>1)==0)&(R<0)))
        h.update(finish(x,D).astype('<i8').tobytes())
    assert bad==0 and lo> -4096 and hi<4096
    if full:
        assert hits==176 and h.hexdigest()==read('domain17.json')['observable_sha256']
        return dict(shift_and_decoder_checked=limit,short_join_underflow=bad,center_cases=hits,
                    approximation_error=[lo,hi],half_step=4096,phase_selector_sha256=h.hexdigest())

def check(full=False):
    base=ROOT.parent/'chair/fusion36/output'
    baseline=json.loads((base/'stages.json').read_text())
    assert hashlib.sha256((base/'invsqrt.kmb').read_bytes()).hexdigest()==baseline['kmb_sha256']
    control=baseline['expected_score']
    assert abs(control-59791.83993347414)<1e-8
    for name in ['blocks.json','gates9.json','trim9.json']:
        data=read(name)
        assert data['inputs']==N and data['mismatches']==data['dirty']==data['sign_errors']==0
    for name in ['certificate.json','domain9.json','domain17.json']:
        data=read(name)
        assert data['inputs']==N and data['inverse_failures']==data['phase_failures']==data['overflows']==0
        assert data['min_slack']>0 and data['max_error_over_tolerance']<1
        phase=33/4*(.56*math.log2(2**64*33/(math.pi*data['min_slack']))+5.3)+.25
        assert abs(phase-data['phase_charge'])<1e-9
    table=rule()
    assert table.shape==(32,32,16) and read('onebit.json')['leaves']==225
    partial={}
    for parity in [False,True]:
        rec=read('hybrid17.json' if parity else 'hybrid_trim.json')
        cert=read('domain17.json' if parity else 'domain9.json')
        assert rec['inputs']==N and rec['arithmetic_and_sign_mismatches']==0
        outside=sum(s[3]+s[4] for s in rec['stages'])
        assert rec['outside']==outside==987
        div=read('trim9.json')
        assert div['products']==rec['linear_including_join']==313.25
        cost=outside+div['products']+cert['phase_charge']+rec.get('decoded_bit',0)
        limit=58000/36-cost
        assert abs(limit-(rec['remaining'] if parity else div['remaining']))<1e-9
        partial['parity' if parity else 'one_overlap']=dict(known=cost,missing_budget=limit,
             phase=cert['phase_charge'],missing=rec['missing'])
    cuts=read('cuts9.json')
    assert all(abs(c['score_floor']-36*(partial['one_overlap']['known']+c['lower']))<1e-6 for c in cuts['combinations'])
    assert abs(cuts['unpriced_budget']-partial['one_overlap']['missing_budget'])<1e-6
    print('Baseline',control,'remaining',[(key,v['missing_budget'])for key,v in partial.items()],flush=True)
    info=parity_audit(full)
    if full:
        summary=dict(baseline=control,baseline_kmb=baseline['kmb_sha256'],new_kmb=None,
                     variants=partial,parity_check=info,inputs=N)
        print(info,flush=True)
        (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':check('--all' in sys.argv)

