# SPDX-License-Identifier: Apache-2.0
"""Install the asymmetric prefix and its selected phase/scale calibration."""
from muxemit import *
from wildspan import graphs
def make(tag='key10',data='window0',parent='key9'):
    info=read(data)['winner'];st=read('stump65_'+data)
    assert st['name']==data and len(info['fit']['support'])==34
    m=read(parent+'_basis')
    g=graphs()
    for t in g:
        f=BASE/f'receipts/wh_{t}_mca.log'
        if f.exists():
            v=[list(map(int,k.strip().split()[1:]))for k in f.read_text(encoding='utf-8-sig').splitlines()if k.startswith('solution')]
            if v:g[t]=v[0]
    assert len(g)==4
    z=project(tag,parent)
    stanza=(BASE/'research/wildblock.py').read_text(encoding='utf8')
    (z/'reduced.py').write_text(stanza.replace('SPEC = None','SPEC = '+repr(g)),encoding='utf8',newline='\n')
    stencil(z,info)
    a,b=post(z,st)
    m.update(model=info,POST_Q1=a,POST_Q2_STUMP=b,round4=True,from_calibration=data,inverse_projection=g)
    write(tag+'_basis',m)
    change(z/'head.py',[('for i in [21,22,23]:','for i in range(21,len(r)):'),('for i in [23,22,21]:','for i in reversed(range(21,len(r))):')])
    k=z/'bm.py'
    s=gap(k.read_text(),'    init(c,v,reg)','    c.tag("BM_TAIL")','''    from reduced import prefix
    z,top_measure=prefix(c,v,F,reg,src)
    c.tag("BM")
    for t in range(12,-1,-1):
        row(c,reg[t+10],src,reg[t:t+10])
        if t>0:tap(c,'post'+str(t),reg,v,F)
''')
    k.write_text(s,encoding='utf8',newline='\n')
if __name__=='__main__':make(*sys.argv[1:])
