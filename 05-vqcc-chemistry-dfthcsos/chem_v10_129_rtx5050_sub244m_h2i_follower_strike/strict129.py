# SPDX-License-Identifier: Apache-2.0
from compile129 import *
def strict(name='lower'):
    # Independently deliver the strict arbitrary-word stream47 control.
    src=ROOT/'exports'/(name+'.npz')
    folder=ROOT/'compiled'/(name+'_strict')
    folder.mkdir(exist_ok=True)
    with np.load(src) as z:
        words=z['angle_words'].astype('u1')
        np.save(folder/'tree_edges.npy',z['tree_edges'])
    shutil.copyfile(src,folder/'submission.npz')
    meta=[]
    for k,x,y in chunks(words,5):
        e,m=best(x^y,'strict',124)
        dst=folder/f'angle_k_{k}.kmb'
        dst.write_bytes(serialize(e.ops,5))
        meta.append(m)
        print(k,m['expected'],peak(),flush=True)
        del e
        gc.collect()
    save(folder/'plans.json',meta)
    verify(folder,words,True,meta)
if __name__=='__main__':strict()
