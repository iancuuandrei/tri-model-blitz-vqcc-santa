from pathlib import Path
def edit(path,*pairs):
    p=Path(path);s=p.read_text()
    for a,b in pairs:
        assert a in s,(a,path)
        s=s.replace(a,b)
    p.write_bytes(s.encode())
edit('native.py',("'relation':'relation.exe',","'relation':'relation.exe','wide38':'wide38.exe','dual38':'dual38.exe',"),("ThreadPoolExecutor(3)","ThreadPoolExecutor(2)"))
edit('verify.sh',('gl11-a-5b7cd58f gl11-b-e1e2c36a gl11-c-8e044773','ds47-a-a33f7692 ds47-b-10c57c45 ds47-c-e702483b'),('-lt 2097152','-lt 1258292'),('        /usr/bin/time -v','        taskset -c 0,1 /usr/bin/time -v'))
edit('archive.py',("glob('gl11-*.json')","glob('ds47-*.json')"),('rss<2*1024*1024','rss<1258292'),("assert len(salts)==3", "assert {x['salt'] for x in salts}=={'ds47-a-a33f7692','ds47-b-10c57c45','ds47-c-e702483b'}\n        assert len(salts)==3"))
s=Path('compiler.py').read_text()
s=s.replace("invoke('joint','one',source,p,'unchanged' if axis else 'blocks',0,int(not axis),4,0)","invoke('synth',source,p,2)")
s=s.replace("optimized=False,axis=False","optimized=False").replace(",'--axis' in sys.argv","")
s=s.replace("if optimized:\n                invoke('synth'","if optimized and set(('U','W','H2_I')).issubset(data) and data['W'].shape==(9,127,45):\n                invoke('synth'")
s=s[:s.index("        invoke('native')")]+"""        invoke('native','cuts','discover_47_spaces','finish','narrow','pad','rank_completion','relation','sieve','solve_47_walsh','subalgebra')
        compile_table('guarded.npz','best',True)
        invoke('verify_all','best')
        if '--fixture' in sys.argv:compile_table('fixture.npz','fixture_check')
    else:raise SystemExit('Use rebuild [--fixture], compile input.npz output [--opt], or compare parent names...')
"""
Path('compiler.py').write_bytes(s.encode())
Path('NOTICE').write_text("""Dual-subspace full-XOR compiler, December 2026

Distributed under Apache-2.0. Derived from the local
chem_astra_gl11_dontcare_fullxor source distribution. New work includes
two-sided restrictions with packed elimination, joint fan correction,
rank-deficient 3+8 experiments, a quotient-accelerated prefix search,
5+6 compilation, and build and verification changes. The three-point
cache interpretation in chem_astra_break_251m_fullxor/spaces.py was
examined for mathematical context. No donor data or basis was read.
All inherited notices follow. The fixed numerical control has external
ancestry. This source package makes no claim to independent chemistry.

"""+Path('NOTICE').read_text())
