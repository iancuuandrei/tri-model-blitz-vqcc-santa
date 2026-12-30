# SPDX-License-Identifier: Apache-2.0
# Modified for #130 control families.
from guard import ROOT,peak
from stream47 import official,km,save,sha,load
import gc
def check(folder):
    cc=list(official.load_circuits(folder))
    assert len(cc)==15
    a=load(folder/'audit.json')
    out=[]
    for i,c in enumerate(cc):
        assert sha((folder/('angle_k_%d.kmb'%i)).read_bytes())==a['records'][i]['sha256']
        wire=0 if i%2==0 else c.num_qubits-1
        bad=cc.copy()
        bad[i]=km.Circuit(str(c).rstrip()+'\nX q%d\n'%wire)
        try:
            official.recover_words_from_circuits(bad,num_vectors=a['A'],num_angles=75,shots_per_address=1,seed=130000+i)
        except official.InvalidCircuits as err:
            print(i,wire,str(err)[:160],flush=True)
            out.append(dict(loader=i,flip=wire,rejected=str(err)[:260]))
        else:raise AssertionError(i)
        del bad
        gc.collect()
    save(ROOT/'receipts'/('mutations_'+folder.name+'.json'),dict(family=a['identity'],seed_base=130000,shots_per_address=1,rejected=out,peak_rss=peak()))
if __name__=='__main__':
    import sys
    for key in sys.argv[1:]:check(ROOT/'compiled'/key)

