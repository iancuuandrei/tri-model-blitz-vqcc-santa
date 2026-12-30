# SPDX-License-Identifier: Apache-2.0
from polish147 import *
def search(src,eta):
    z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    r=audit(q)
    for i in range(3):
        w,o,st=co.fit(raw,q,w,o,210,12.,eta*1.e-6,.01994)
        w,o=polish(w,o,100)
        m=re.screen(raw,q,e,w,o)
        print('RESULT',eta,i,m,guard140.peak_rss_bytes(),flush=True)
        dst=ROOT/'exports'/f'fixed{eta}_{i}.npz'
        np.savez(dst,**dict(z,W=w,H2_I=o+w.sum(1)))
        assert np.array_equal(np.load(dst)['angle_words'],q) and audit(q)==r
if __name__=='__main__':search(sys.argv[1],int(sys.argv[2]))
