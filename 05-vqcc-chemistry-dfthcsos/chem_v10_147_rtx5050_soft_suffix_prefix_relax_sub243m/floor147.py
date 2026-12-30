# SPDX-License-Identifier: Apache-2.0
from polish147 import *
def floor(src,eta):
    z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    r=audit(q)
    alpha=16.
    for i in range(4):
        w,o,st=co.fit(raw,q,w,o,280,alpha,eta*1.e-6,.01985 if i==0 else .01977)
        w,o=polish(w,o,90)
        m=re.screen(raw,q,e,w,o)
        print('RESULT',eta,i,m,guard140.peak_rss_bytes(),flush=True)
        dst=ROOT/'exports'/f'floor{eta}_{i}.npz'
        np.savez(dst,**dict(z,W=w,H2_I=o+w.sum(1)))
        assert np.array_equal(np.load(dst)['angle_words'],q) and audit(q)==r
        if m['e1_mHa']>19.99:alpha*=1.6
        elif m['e1_mHa']<19.92:alpha*=.8
if __name__=='__main__':floor(sys.argv[1],int(sys.argv[2]))
