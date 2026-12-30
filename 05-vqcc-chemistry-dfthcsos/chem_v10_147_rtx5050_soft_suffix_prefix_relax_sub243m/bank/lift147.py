# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('full147.py').read_text()
a=src.index('            key=os.environ')
b=src.index('            got = _steer_192',a)
src=src[:a]+'''            key=os.environ['TRACE147']
            trace=(Path(__file__).parent.parent/'logs'/(key+'.log')).read_text()
            observed={int(a):int(b.replace(',','')) for a,b in re.findall(r'lock HIT d=(\\d+) .*?steps=([\\d,]+)',trace)}
            if key.startswith("full") and d_cur==72:rng=np.random.default_rng(int(key[4:]))
            if d_cur in observed:step_bud=-observed[d_cur]
            elif d_cur==1+max(observed):rng=np.random.default_rng(pose_seed)
            if step_bud>0:step_bud=max(step_bud,16000000)
''' +src[b:]
src=src.replace('        print(\'FULL\',', '''        # Lift the active anchor and base subspace exactly but leave the
        # remaining wires free to span the singleton direction.
        vals=anchors_steer+free_steer
        pt,kr=_rref_kernel([x&((1<<184)-1) for x in vals],184,[x>>184 for x in vals])
        T=pt^dot(int.from_bytes(rand.bytes(23),'little')&((1<<len(kr))-1),kr)
        assert all(_lift(x,T,184)==x for x in vals)
        pairs=[(o,a,b,_lift(F,T,184),_lift(G,T,184)) for o,a,b,F,G in pairs]
        print('FULL',''')
src=src.replace('scan_unem = pre_cut_unem if pre_cut_unem else unemitted','scan_unem = [unemitted[0]] if len(stack)<4 else (pre_cut_unem if pre_cut_unem else unemitted)').replace('if not cur_1away and len(unemitted) >= 2:', 'if len(stack)==4 and not cur_1away and len(unemitted) >= 2:')
src=src.replace('if debug and gap_cur >= 20:', 'if debug:')
Path('lifted147.py').write_text(src)
b=Path('try147.py').read_text().replace('from full147','from lifted147').replace("os.environ['TRACE147']='d155'","os.environ['TRACE147']=sys.argv[4]")
Path('trylift147.py').write_text(b)

