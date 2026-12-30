from pathlib import Path
def edit(p,s):p.write_text(s,newline='\n')
p=Path('hybrid77.cpp')
s=p.read_text().split('static bool extract_cover_l7')[0]
s=s[:s.index(' * Exports:')]+' * V8 Linux port uses the L8 kernel here and leader.cpp for L7 and steering.\n */\n'+s[s.index('#include <cstdint>',s.index(' * Exports:')):]
s=s.replace('#include <thread>','').replace('#ifdef __AVX512F__\n#include <immintrin.h>\n#endif','')
s=s[:s.index('    std::vector<std::thread>')]+'    n_threads=1;\n    worker(0);\n'+s[s.index('    int win = best_rst.load()'):]
edit(p,s)
p=Path('leaders.py')
edit(p,p.read_text().replace('"hybrid77.dll" if os.name == "nt" else "hybrid77.so"','"leader.dll" if os.name == "nt" else "leader.so"'))
p=Path('sym85.py')
edit(p,p.read_text().replace('    fn = lib.solve_pairs_beam_l7_gen','    import leader\n    fn = leader.lib.solve_pairs_beam_l7_gen'))
for n in ['leader','hybrid77','tags96','chain','coset93','pair96']:
    p=Path(n+'.cpp')
    s=p.read_text().replace('#include <cmath>\n#include <array>','#include <cstdlib>\n#include <stddef.h>')
    if n=='leader':s=s.replace('#ifdef __AVX512F__','#if defined(__AVX512F__) && !defined(V8_LOW_MEMORY_BUILD)')
    edit(p,s)
p=Path('build_linux_so.sh')
edit(p,p.read_text().replace('g++ -std=c++20','g++ -std=c++20 '+"$"+'{V8_CXX_FLAGS:-}').replace('ggc-min-expand=12','ggc-min-expand=25'))
p=Path('../wsl_smoke.sh')
edit(p,p.read_text().replace('export CUDA_VISIBLE_DEVICES','export V8_CXX_FLAGS=-DV8_LOW_MEMORY_BUILD CUDA_VISIBLE_DEVICES'))

