"""Use idle physical slots on inverse rows. Do not touch the retained digits."""
from lastpass import *

def physical(cap):
    with last_rule() as (net,_):
        return assemble.build(cap,True,lambda q:adapt(q,net),borrow=True)

def sweep_widths():
    rows=[]
    for q in range(39,51):
        c,data=physical(q)
        score=q*(price(c)+read(HOME/'last_angles.json')['charge'])
        rows.append(dict(width=q,linear=data['base_linear'],shift=data['synthesis'],
                         other=data['outside'],expected=score))
    best=min(rows,key=lambda a:a['expected'])
    print('selected',best,flush=True)
    save('widths.json',rows)
    return best['width']

if __name__=='__main__':
    cap=sweep_widths()
    with last_rule() as (net,_):
        f=lambda n:adapt(n,net)
        assemble.publish('reuse',cap,True,f,borrow=True)

