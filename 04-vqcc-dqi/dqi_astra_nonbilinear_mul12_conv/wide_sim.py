# SPDX-License-Identifier: Apache-2.0
"""Lockstep native kmbsim verification, same gate and sign semantics. 8 batches per pass."""
from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parent
def make():
    s=(root/'kmbsim.cpp').read_text()
    def change(a,b):
        nonlocal s
        assert a in s,a
        s=s.replace(a,b)
    change('static const int W = 4; // 256 shots','static const int W=32; static const int SHOTS=64*W;')
    change('in.nshots / 256','in.nshots / SHOTS')
    change('s < 256;', 's < SHOTS;')
    change('bt * 256 + s','bt * SHOTS + s')
    change('shots_done += 256;', 'shots_done += SHOTS;')
    change('V ones = {~0ull, ~0ull, ~0ull, ~0ull};','V ones; memset(ones,255,sizeof(ones));')
    change('if (argc > argi)', 'if(mode!="verify" || in.nshots % SHOTS) return 2; if (argc > argi)')
    change('uint64_t* x = Q(qa); uint64_t* y = Q(qb);','uint64_t* __restrict x = Q(qa); uint64_t* __restrict y = Q(qb);')
    # Explicit nonaliasing is valid only on disjoint quantum gate arguments.
    change('uint64_t* z = Q(qc);','uint64_t* __restrict z = Q(qc);')
    change('Rng rng(0x5eed0000ull + bt * 7919ull + 13);','Rng rng(0x15eed0000ull + bt * 7919ull + 13);')
    change('if ((bt + 1) % 16 == 0', 'if ((bt + 1) % 5 == 0')
    source=root/'tmp/wide.cpp'
    source.write_text(s)
    subprocess.run(['g++','-std=c++20','-O3','-march=native','-mprefer-vector-width=512',str(source),'-o',str(root/'tmp/wide.exe')],check=True)
if __name__=='__main__':
    make()
    from smoke import main
    main(Path('dqi.kmb'),Path('receipts/full_native'),400,'wide.exe')
