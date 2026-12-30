# SPDX-License-Identifier: Apache-2.0
from common import *
from fusion80 import compile80
from partial80 import sparse80
from trace80 import verify_trace
import io
if __name__=='__main__':
    z=np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False)
    x,y=z['x'],z['y'];t,b,ex,use,beam,six=map(int,z['opt'])
    if six:
        from chains80 import narrow
        g=(x>>6)^((x>>5)&1)
        assert np.array_equal(g,(y>>6)^((y>>5)&1))
        if use:assert np.array_equal(g,g[::16][np.arange(len(g))//16])
        ops,s=narrow(x,y,g[::16],80,use_gauge=bool(use))
    elif b<6:
        assert ex and use and 1<=t<=2 and b>=3
        ops,s=sparse80(x,y,t,b)
    else:
        assert b==6 and 0<=t<=3
        ops,s=compile80(x,y,t,4 if not t else 3 if t<3 else 2,ex and t,use,beam)
    r=verify_trace(ops,x,y)
    assert r['ccx']==s['ccx']
    print(json.dumps(dict(s,**r,peak=rss())))

