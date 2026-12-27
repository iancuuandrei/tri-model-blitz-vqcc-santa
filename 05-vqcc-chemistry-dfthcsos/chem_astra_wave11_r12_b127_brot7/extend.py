# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
C=Path("compiler")
p=C/'loader.py'
s=p.read_text()
s=s.replace("    q=z['angle_words'];E=", """    extra={}
    if mode=='sorted':
        from relabel import reindex
        extra=reindex(z)
    q=z['angle_words'];E=""")
s=s.replace('q,sign=fold(q,E,mode==\'fold\')',"q,sign=fold(q,E,mode in ('fold','sorted'))")
s=s.replace("    assert np.array_equal(deadmask(q,E),dead)", "    if extra:q=(q&~1)|(before&1)\n    assert np.array_equal(deadmask(q,E),dead)").replace("info=dict(mode=mode,", "info=dict(relabel=extra,mode=mode,")
s=s.replace('def synth(d,k,low,trace=False):','def synth(d,k,low,trace=False,sorted_form=False):')
s=s.replace('D=np.pad(d,((0,len(a)-len(d)),(0,0)))[idx]',"""D=np.pad(d,((0,len(a)-len(d)),(0,0)))
    if sorted_form:
        assert len(a)-len(d)==1 and low==3
        D[-1]=d[-1]^d[0]^d[1]
    D=D[idx]""")
s=s.replace('synth(d,k,low,trace=bool(limit))',"synth(d,k,low,trace=bool(limit),sorted_form=mode=='sorted')")
p.write_text(s,newline='\n')
p=C/'chain.py';s=p.read_text()
s=s.replace("def plant(src,J):","def plant(src,J,sort):")
s=s.replace(";E=z['tree_edges'];org=z['angle_words']", """
    extra={}
    if sort:
        from relabel import reindex
        extra=reindex(z)
    E=z['tree_edges'];org=z['angle_words']""")
s=s.replace("    assert np.array_equal(deadmask(out,E),dead)", "    if sort:out=(out&~1)|(pre&1)\n    assert np.array_equal(deadmask(out,E),dead)")
s=s.replace("return z,dict(mode=", "return z,dict(relabel=extra,mode=")
s=s.replace("J=6,limit=0","J=6,sort=False,limit=0").replace("plant(src,J)","plant(src,J,sort)")
s=s.replace("D[len(d):]=d[-1]", "D[len(d):]=d[-1]\n        if sort:D[-1]=d[-1]^d[0]^d[1]")
s=s.replace("int(sys.argv[3]))","int(sys.argv[3]),'sorted' in sys.argv[4:])")
p.write_text(s,newline='\n')
