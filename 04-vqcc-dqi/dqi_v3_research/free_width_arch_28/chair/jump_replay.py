# SPDX-License-Identifier: Apache-2.0
"""A separate physical regression on the conjugated tape. The two
new triple gaps are part of the same bit planes as all weighted rows.
Scope ends at X^h D,X^h A. No assumption of free conversion to H_h."""
from reorder import *
from orientation import j
def load_jump():
    path=ROOT/'max_jumps'/'check.py'
    assert digest(path)=='9747842b007cdd0211e694dec92cdb012fc4248850a4b205766fe177ec015a49'
    sp=importlib.util.spec_from_file_location('dqi28_jump',path)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def main():
    q='--fast' in sys.argv
    m=load_jump();_,extra,_,labels=examples()
    raw=j.data6()[j.COHORTS['weighted']][:,:70]
    if q:raw=raw[::79]
    raw=np.vstack((raw,extra[:3]))
    n=len(raw);t=np.empty((n,70),np.uint16);z=np.empty_like(t);o=np.empty((n,71),np.uint16)
    counts=Counter()
    for start in range(0,n,2048):
        ix=slice(start,start+2048)
        x=A.sq(raw[ix].T[::-1].astype(np.int32))
        tape,hist,c=A.ref.all_digits(x)
        counts.update(hist)
        zip0,y,pos,ends=m.oracle(tape.reshape(35,2,-1))
        dd,aa,c2=A.ref.reverse_order(tape);eq(pos,c);eq(c,c2);eq(y,np.vstack((dd,aa)))
        t[ix]=tape.T;z[ix]=zip0.reshape(70,-1).T;o[ix]=y.T
    assert counts[3]==2 and max(counts)==3
    if not q:
        prev=load(ROOT/'receipts'/'conjugate.json')['VERIFIED']['physical']
        assert sha(t[:-3])==prev['source_sha'] and sha(A.SQRT[o[:-3]].astype(np.uint16))==prev['pair_sha']
    r=m.execute(t,z,o,1)
    assert r['total_T']==111380 and r['peak_Q']==880
    print('VERIFIED triple cases',n,counts,r['total_T'],r['sign_lane_pairs'],flush=True)
    finish('jump_replay',dict(check=r,labels=labels[:3],blocks=dict(counts)),
        scope='All weighted tapes plus the three fresh examples. Separate gate test for the column and probe only.')
if __name__=='__main__':main()
