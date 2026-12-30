from pathlib import Path
p=Path('build.py')
s=p.read_text()
p.write_text(s[:s.index('ct.c_uint32')] + 'ct.c_size_t.from_buffer(bounds.info,112).value=420000000\n'+s[s.index('if not bounds.K'):])
p=Path('involution61.cpp')
s=p.read_text()
p.write_text(s[:s.index(' *   1.')]+' *   V6 uses only the bounded decomposition in paired.py.\n'+s[s.index(' *   2.'):s.index('/* ===')]+s[s.index('struct Vec192 {'):])
p=Path('schedule.py')
s=p.read_text()
s=s[:s.index('lib.solve_pairs_beam')]+s[s.index('lib.steer_192_mt'):]
s=s[:s.index('    A, m = D_active.shape')] + '''    from paired import bounded
    assert not Z_dead_banks
    return bounded(D_active)

''' + s[s.index('def _choose_phi_184'):]
p.write_text(s)
p=Path('paired.py')
s=p.read_text().replace('assert d.shape==(1473,30)','assert 1024<len(d)<=1473 and d.shape[1]==30\n    H=(len(d)+6)//8').replace('20<=width<30','0<=width<=30')
s=s.replace('vals=mixed(d,8)[:1472].reshape(184,8,30)[:,1:,:]','''# Pad the last M16 bank with zero mixed difference, not arbitrary words.
    # This preserves both the M16 decomposition and every physical M8 row.
    pad=(-len(d))%16
    if pad:
        a=np.arange(len(d),len(d)+pad)
        tail=d[a%16]^d[:1]^d[(a//16)*16]
        d=np.vstack([d,tail])
    vals=mixed(d,8)[:H*8].reshape(H,8,30)[:,1:,:]''').replace('np.arange(184)','np.arange(H)').replace("bitorder='little')\n            replay","bitorder='little')[:H]\n            replay")
p.write_text(s)
p=Path("train.py")
s=p.read_text()
i=s.index('    d,v=scipy.linalg.eigh')
j=s.index('    path=[',i)
s=s[:i]+'''    if name not in ("B","C","D","F"):
'''+''.join('    '+x for x in s[i:j].splitlines(True))+s[j:]
p.write_text(s)
p=Path('endgame.py')
s=p.read_text()
s=s[:s.index('STEMS=')]+'STEMS=dict(A="base_11_127_42",B="base_10_127_47",C="base_9_127_53",D="base_11_127_37",E="base_11_127_39",F="base_12_111_44")\n'+s[s.index('class LogCPU'):]
s=s.replace('        assert "torch" not in sys.modules','''            from certify import verify_release
            verify_release(HERE/fn,check_base=True)
        assert "torch" not in sys.modules''')
p.write_text(s)
