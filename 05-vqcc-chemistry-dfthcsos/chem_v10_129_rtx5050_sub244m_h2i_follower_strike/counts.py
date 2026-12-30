# SPDX-License-Identifier: Apache-2.0
from stream47 import *
from verify47 import chunks
for f in sys.argv[1:]:
    with np.load(f) as z:
        q=z['angle_words'].astype('u1')
        print(f,sha(Path(f).read_bytes()),q.shape,signok(q))
        for k,x,y in chunks(q,5):
            model=contract(x^y)
            print(k,len(model[1]),model[-1],end=' / ')
        print(flush=True)
