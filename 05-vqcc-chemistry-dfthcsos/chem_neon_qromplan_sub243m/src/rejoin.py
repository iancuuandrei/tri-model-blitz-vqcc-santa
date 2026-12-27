# SPDX-License-Identifier: Apache-2.0
"""Regenerate the next delta after any zero-radius changes in the preceding batch."""
from reduced import *
def join(src,k,dst,seed,movable=False):
    d=dict(np.load(Path(src)/'factor.npz'))
    w=d['angle_words']
    dead=deadmask(w,d['tree_edges']) if movable else None
    root=Path(dst); root.mkdir(exist_ok=True)
    rep=build_reduced(k,None,root,seed,w,dead)
    np.savez(root/'factor.npz',**d)
    (root/'rejoin.json').write_text(json.dumps(rep,indent=2)+'\n')
    return rep
if __name__=='__main__':join(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),len(sys.argv)>5)
