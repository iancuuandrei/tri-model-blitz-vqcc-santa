# SPDX-License-Identifier: Apache-2.0
"""R30. Run the entire mixed boundary with jumps, all masks and restored
raw jet prefix. No degree or pivot flags cross the source boundary."""
from sparse30 import *
from conjugate import family as plain_family
class Triple:
    family=staticmethod(plain_family)
    @staticmethod
    def synth(s,reg):
        rec={};f=four(s,reg,rec,False)
        assert f==[757,535,711,542] and s.live==840
        out,ticket=column(s,reg)
        return out,(rec,ticket),0
    @staticmethod
    def undo(s,reg,book):
        rec,ticket=book
        uncolumn(s,reg,ticket)
        b=four(s,reg,rec,True)
        assert b==[1309,928,984,542] and not rec

def extra(internal,tape):
    assert tape
    x,_,raw,oracle,meta=stress(False,False)
    u=A.sq(raw[:,::-1].T.astype(np.int32))
    t,hist,m=A.ref.all_digits(u);d,p,c=A.ref.reverse_order(t)
    eq(m,c);assert set(hist)<={1,3} and hist[3]>=2,hist
    a=make_A(A.sq(x.astype(np.int32)).astype(np.uint16),A.sq(raw.astype(np.int32)).astype(np.uint16))
    lam=mul(d[35],I[a[:,35].astype(np.int32)])
    assert lam.all();eq(np.vstack((d,p)),mul(a.T.astype(np.int32),lam))
    pair=A.SQRT[np.vstack((d,p))].T.astype(np.uint16)
    natural=t.T.astype(np.uint16)
    source=partial(natural,raw)
    return source,pair,raw,oracle,dict(numerator='A2464',domain='R29 thirteen challenge rows, 2 fresh triples and a zero final pivot',
           triple_count=int(hist[3]),series_input_digits=4,prepared_q_digits=31,reference_tape_sha=sha(natural))
def run(column_class=Triple,cap=880,tag='triple30'):
    quick='--fast' in sys.argv
    d,op=ready()
    # The fixture hook selects a separate comparison oracle on the external
    # challenge cohort. The solver, scan and mixed boundary use identical gates.
    opts=dict(kernel=op,folded=column_class,gain=gains())
    challenge=integrated(True,True,cap,make_input=extra,word_oracle=lambda t:stress_oracle(d,t),**opts)
    reference=load(R29/'receipts'/'last.json')['VERIFIED']['challenging']
    for k in ('raw_sha','opening'):assert challenge[k]==reference[k],k
    for k in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
        assert challenge['scan'][k]==reference['scan'][k],k
    if quick:return
    v=integrated(False,True,cap,make_input=mixed,word_oracle=lambda t:word(d,t),**opts)
    prev=load(R29/'receipts'/'safe4.json')['VERIFIED']['physical']
    for k in ('raw_sha','source_sha','padded_sha','scan_sha','opening','reference_tape_sha'):
        assert v[k]==prev[k],k
    for k in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
        assert v['scan'][k]==prev['scan'][k],k
    assert challenge['ledger']==v['ledger'] and challenge['lifetimes']==v['lifetimes']
    save30(tag,dict(physical=v,challenge=challenge,order=list(d.D)),
        'Physical 4 raw jets + 31 natural digits, length 1 and 3 blocks, repaired last pivot. Formation of 31 higher digits, longer jumps and prior pivot exceptions remain.')
if __name__=='__main__':run()
