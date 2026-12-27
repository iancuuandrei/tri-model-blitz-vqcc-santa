# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json
def update(name,a,b):
 p=Path(name);s=p.read_text();assert a in s,a;p.write_text(s.replace(a,b),newline='\n')
update('emit.py',"    assert len(prog['gates'])==2 and borrow","    from sharpen import cubic\n    if len(prog['gates'])==2 and cubic(c,inputs,target,prog):return\n    assert len(prog['gates'])==2 and borrow")
update('scale.py','    c.ccx(i, j, g)\n    c.free_([g])','    c.and_erase(i,j,g)')
update('scale.py','    c.scale_debt=c.bit()','    c.small_debts=[c.bit(),c.bit()]\n    c.install(len(c.ops),lambda:[c.z(x,m) for x,m in zip([i,j],c.small_debts)])\n    c.scale_debt=c.bit()')
update('scale.py','''    def repeat():
        for t, p in zip(F[:2], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)''','''    def repeat():
        # End class bits are ordinary binary k. Compute and measure the
        # two lost bits of the saturation, then pay when the fold is reversed.
        for t,m in zip(F[:2],c.small_debts):
            c.x(t)
            h=c.and_compute(t,g)
            c.x(t);c.cx(h,t)
            c.ops.append(('HMR',h,m));c.free_([h])''')
update('scale.py','target.astype(int),32','target.astype(int),1024')
update('rankfit.py','        if price<best:', '        if price<best:')
update('rankfit.py','            best=price;out=perm','            best=price;out=perm\n            if price[0]<=8: break')
update('scale.py',"    order=[search(k,cols_,target.astype(int),1024) for k,cols_,target in [('i',pre,U),('j',pre,V),('h',post,k>=8)]]","    order=orders(pre,post,U,V,k)")
update('scale.py','@lru_cache(None)','''def compute_orders(pre,post,U,V,k):
    from rankfit import search
    return [search(label,cols_,target.astype(int),1024) for label,cols_,target in [('i',pre,U),('j',pre,V),('h',post,k>=8)]]
def orders(pre,post,U,V,k):
    import json
    file=ROOT/'analysis'/'orders.json'
    if not file.exists():
        a=compute_orders(pre,post,U,V,k)
        file.write_text(json.dumps(a))
    return json.loads(file.read_text())

@lru_cache(None)''')

