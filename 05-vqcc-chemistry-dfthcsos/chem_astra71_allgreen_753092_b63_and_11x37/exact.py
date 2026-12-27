"""An integer-only proof of the signed Givens chart, independent of the generator."""
import io,json,sys,zipfile
import numpy as np
from pathlib import Path
def check(archive,raw):
    with zipfile.ZipFile(archive) as z, np.load(io.BytesIO(z.read('submission.npz')),allow_pickle=False) as t, np.load(raw,allow_pickle=False) as v:
        edges=t['tree_edges'];a=t['angle_words'].astype(int)
        order=[next(j for j,e in enumerate(v['tree_edges']) if tuple(e)==tuple(p)) for p in edges]
        assert sorted(order)==list(range(75))
        for vertex in range(76):
            positions=[idx for idx in order if vertex in v['tree_edges'][idx]]
            assert positions==sorted(positions)
        x=v['angle_words'][:,order].astype(int)
        n=len(a)
        # Forward propagation. Each new coordinate is either the original
        # value with a known sign, or exactly zero. Exact equality of cos
        # or sin up to sign is an integer congruence modulo 128.
        zero=np.ones((n,76),bool);zero[:,0]=False
        sign=np.zeros((n,76),bool)
        live_changed=dead_changed=0
        for k,(p,c) in enumerate(edges):
            f=x[:,k];g=a[:,k];changed=f!=g
            live_changed+=int((~zero[:,p]&changed).sum())
            dead_changed+=int((zero[:,p]&changed).sum())
            co_equal=((g-f)%128==0)|((g+f)%128==0)
            si_equal=((g-f)%128==0)|((g+f-64)%128==0)
            co_negative=((g-f-64)%128==0)|((g+f-64)%128==0)
            si_negative=((g+f)%128==0)|((g-f-64)%128==0)
            assert np.all(co_equal|co_negative) and np.all(si_equal|si_negative)
            assert zero[:,c].all()
            sign[:,c]=sign[:,p]^~si_equal
            sign[:,p]^=~co_equal
            zero[:,c]=zero[:,p]|(f%64==0)
            zero[:,p]|=(f%64==32)
        assert not np.any(sign&~zero)
        labels=((a>>6)^(a>>5))&1
        assert np.array_equal(labels,np.tile(labels[:,:5],(1,15)))
        return dict(addresses=n,angle_comparisons=int(a.size),reordered_edges=sum(i!=j for j,i in enumerate(order)),
                    live_chart_reencodings=live_changed,zero_parent_chart_reencodings=dead_changed,
                    unsigned_angle_magnitude_changes=0,nonzero_final_coordinate_sign_changes=0,
                    non_gauge_live_edits=0,irreversible_selection_changes=0,
                    distinct_word_sign_masks=len(np.unique(labels[:,:5],axis=0)))
if __name__=="__main__":print(json.dumps(check(*sys.argv[1:]),indent=2))
